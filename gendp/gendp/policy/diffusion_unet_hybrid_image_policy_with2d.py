from typing import Dict, OrderedDict
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, reduce
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler

from gendp.model.common.normalizer import LinearNormalizer
from gendp.policy.base_image_policy import BaseImagePolicy
from gendp.model.diffusion.conditional_unet1d import ConditionalUnet1D
from gendp.model.diffusion.mask_generator import LowdimMaskGenerator
from gendp.common.robomimic_config_util import get_robomimic_config
from robomimic.algo import algo_factory
from robomimic.algo.algo import PolicyAlgo
import robomimic.utils.obs_utils as ObsUtils
import robomimic.models.obs_core as rmoc
from robomimic.models.obs_nets import ObservationGroupEncoder
import gendp.model.vision.crop_randomizer as dmvc
from gendp.common.pytorch_util import dict_apply, replace_submodules


class DiffusionUnetHybridImagePolicy(BaseImagePolicy):
    def __init__(self, 
            shape_meta: dict,
            noise_scheduler: DDPMScheduler,
            horizon, 
            n_action_steps, 
            n_obs_steps,
            num_inference_steps=None,
            obs_as_global_cond=True,
            crop_shape=(76, 76),
            diffusion_step_embed_dim=256,
            down_dims=(256,512,1024),
            kernel_size=5,
            n_groups=8,
            cond_predict_scale=True,
            obs_encoder_group_norm=False,
            eval_fixed_crop=False,
            feat_proc='none', # 'none', 'linear', 'mlp'
            compositional=True,
            part_decomp=False,
            # parameters passed to step
            **kwargs):
        super().__init__()
        assert not (part_decomp and compositional) # cannot be both

        # parse shape_meta
        action_shape = shape_meta['action']['shape']
        assert len(action_shape) == 1
        action_dim = action_shape[0]
        obs_shape_meta = shape_meta['obs']
        obs_config = {
            'low_dim': [],
            'rgb': [],
            'depth': [],
            'scan': [],
            'spatial': [],
            'tactile': [],
        }
        obs_key_shapes = dict()
        for key, attr in obs_shape_meta.items():
            shape = attr['shape']
            obs_key_shapes[key] = list(shape)

            type = attr.get('type', 'low_dim')
            if type == 'rgb':
                obs_config['rgb'].append(key)
            elif type == 'low_dim':
                obs_config['low_dim'].append(key)
            elif type == 'spatial':
                obs_config['spatial'].append(key)
            elif type == 'depth':
                obs_config['depth'].append(key)
            elif type == 'tactile':
                obs_config['tactile'].append(key)
            else:
                raise RuntimeError(f"Unsupported obs type: {type}")

        # get raw robomimic config
        config = get_robomimic_config(
            algo_name='bc_rnn',
            hdf5_type='image',
            task_name='square',
            dataset_type='ph')
        
        with config.unlocked():
            # set config with shape_meta
            config.observation.modalities.obs = obs_config

            if crop_shape is None:
                for key, modality in config.observation.encoder.items():
                    if modality.obs_randomizer_class == 'CropRandomizer':
                        modality['obs_randomizer_class'] = None
            else:
                # set random crop parameter
                ch, cw = crop_shape
                for key, modality in config.observation.encoder.items():
                    if modality.obs_randomizer_class == 'CropRandomizer':
                        modality.obs_randomizer_kwargs.crop_height = ch
                        modality.obs_randomizer_kwargs.crop_width = cw

        # init global state
        ObsUtils.initialize_obs_utils_with_config(config)

        # load model
        encoder_kwargs = ObsUtils.obs_encoder_kwargs_from_config(config.observation.encoder)
        observation_group_shapes = OrderedDict()
        observation_group_shapes["obs"] = OrderedDict(obs_key_shapes)
        
        # update arg for feature processing
        if feat_proc == 'none':
            encoder_kwargs['spatial']["core_kwargs"]["use_feats"] = False
            encoder_kwargs['spatial']["core_kwargs"]["preproc_feats"] = False
            encoder_kwargs['spatial']["core_kwargs"]["proj_feats"] = False
        elif feat_proc == 'linear':
            encoder_kwargs['spatial']["core_kwargs"]["use_feats"] = True
            encoder_kwargs['spatial']["core_kwargs"]["preproc_feats"] = False
            encoder_kwargs['spatial']["core_kwargs"]["proj_feats"] = True
        elif feat_proc == 'mlp':
            encoder_kwargs['spatial']["core_kwargs"]["use_feats"] = True
            encoder_kwargs['spatial']["core_kwargs"]["preproc_feats"] = True
            encoder_kwargs['spatial']["core_kwargs"]["proj_feats"] = False
        elif feat_proc == 'distill':
            encoder_kwargs['spatial']["core_kwargs"]["use_feats"] = True
            encoder_kwargs['spatial']["core_kwargs"]["preproc_feats"] = False
            encoder_kwargs['spatial']["core_kwargs"]["proj_feats"] = False
        else:
            raise ValueError(f"Unsupported feat_proc: {feat_proc}")
        
        # update arg for compositional
        # when using seg, must be compositional
        if 'd3fields' in shape_meta['obs']:
            use_seg = False
            if use_seg:
                assert compositional
            else:
                assert not compositional
        if compositional:
            encoder_kwargs['spatial']["core_kwargs"]["compositional"] = True
            encoder_kwargs['spatial']["core_kwargs"]["use_pos"] = True
            encoder_kwargs['spatial']["core_kwargs"]["decomp_part"] = False
        elif part_decomp:
            encoder_kwargs['spatial']["core_kwargs"]["compositional"] = False
            encoder_kwargs['spatial']["core_kwargs"]["use_pos"] = False
            encoder_kwargs['spatial']["core_kwargs"]["decomp_part"] = True
        else:
            encoder_kwargs['spatial']["core_kwargs"]["compositional"] = False
            encoder_kwargs['spatial']["core_kwargs"]["use_pos"] = False
            encoder_kwargs['spatial']["core_kwargs"]["decomp_part"] = False

        if 'd3fields' in shape_meta['obs'] and 'contact_field' in shape_meta['obs']['d3fields']:
            encoder_kwargs['spatial']["core_kwargs"]["contact_field_dim"] = shape_meta['obs']['d3fields']['contact_field']['dimension']
        else:
            encoder_kwargs['spatial']["core_kwargs"]["contact_field_dim"] = 0
        
        # Configure tactile encoder based on input shape
        # If tactile shape is 3D (C, H, W), use TactileConv2dCore
        # If tactile shape is 2D (C, N), use TactileCore
        tactile_keys = obs_config.get('tactile', [])
        if len(tactile_keys) > 0:
            # Check the first tactile key to determine encoder type
            first_tactile_key = tactile_keys[0]
            tactile_shape = obs_shape_meta[first_tactile_key]['shape']
            
            if len(tactile_shape) == 3:
                # 3D shape (C, H, W) -> use 2D conv encoder
                encoder_kwargs['tactile']['core_class'] = 'TactileConv2dCore'
                print(f"Using TactileConv2dCore for tactile data with shape {tactile_shape}")
            elif len(tactile_shape) == 2:
                # 2D shape (C, N) -> use PointNet-style encoder
                encoder_kwargs['tactile']['core_class'] = 'TactileCore'
                print(f"Using TactileCore for tactile data with shape {tactile_shape}")
            else:
                raise ValueError(f"Unsupported tactile shape: {tactile_shape}")
        
        # encoder_kwargs['tactile']['core_kwargs'] = encoder_kwargs['spatial']["core_kwargs"]
        encoder_kwargs['tactile']['core_kwargs']['output_dim'] = 16

        encoder = ObservationGroupEncoder(
            observation_group_shapes=observation_group_shapes,
            encoder_kwargs=encoder_kwargs,
        )
        obs_encoder = encoder.nets['obs']
        
        ### DEPRECATED: use robomimic algo instead
        # policy: PolicyAlgo = algo_factory(
        #         algo_name=config.algo_name,
        #         config=config,
        #         obs_key_shapes=obs_key_shapes,
        #         ac_dim=action_dim,
        #         device='cpu',
        #     )

        # obs_encoder = policy.nets['policy'].nets['encoder'].nets['obs']
        
        if obs_encoder_group_norm:
            # replace batch norm with group norm
            replace_submodules(
                root_module=obs_encoder,
                predicate=lambda x: isinstance(x, nn.BatchNorm2d),
                func=lambda x: nn.GroupNorm(
                    num_groups=x.num_features//16, 
                    num_channels=x.num_features)
            )
            # obs_encoder.obs_nets['agentview_image'].nets[0].nets
        
        # obs_encoder.obs_randomizers['agentview_image']
        if eval_fixed_crop:
            replace_submodules(
                root_module=obs_encoder,
                predicate=lambda x: isinstance(x, rmoc.CropRandomizer),
                func=lambda x: dmvc.CropRandomizer(
                    input_shape=x.input_shape,
                    crop_height=x.crop_height,
                    crop_width=x.crop_width,
                    num_crops=x.num_crops,
                    pos_enc=x.pos_enc
                )
            )

        # create diffusion model
        obs_feature_dim = obs_encoder.output_shape()[0]
        input_dim = action_dim + obs_feature_dim
        global_cond_dim = None
        if obs_as_global_cond:
            input_dim = action_dim
            global_cond_dim = obs_feature_dim * n_obs_steps

        model = ConditionalUnet1D(
            input_dim=input_dim,
            local_cond_dim=None,
            global_cond_dim=global_cond_dim,
            diffusion_step_embed_dim=diffusion_step_embed_dim,
            down_dims=down_dims,
            kernel_size=kernel_size,
            n_groups=n_groups,
            cond_predict_scale=cond_predict_scale
        )

        # create diffusion model for action2d (2D UV trajectories)
        action2d_dim = 2
        input_dim_2d = action2d_dim + obs_feature_dim
        global_cond_dim_2d = None
        if obs_as_global_cond:
            input_dim_2d = action2d_dim
            global_cond_dim_2d = obs_feature_dim * n_obs_steps
        
        model_2d = ConditionalUnet1D(
            input_dim=input_dim_2d,
            local_cond_dim=None,
            global_cond_dim=global_cond_dim_2d,
            diffusion_step_embed_dim=diffusion_step_embed_dim,
            down_dims=down_dims,
            kernel_size=kernel_size,
            n_groups=n_groups,
            cond_predict_scale=cond_predict_scale
        )

        self.obs_encoder = obs_encoder
        self.model = model
        self.model_2d = model_2d
        self.noise_scheduler = noise_scheduler
        self.mask_generator = LowdimMaskGenerator(
            action_dim=action_dim,
            obs_dim=0 if obs_as_global_cond else obs_feature_dim,
            max_n_obs_steps=n_obs_steps,
            fix_obs_steps=True,
            action_visible=False
        )
        self.mask_generator_2d = LowdimMaskGenerator(
            action_dim=action2d_dim,
            obs_dim=0 if obs_as_global_cond else obs_feature_dim,
            max_n_obs_steps=n_obs_steps,
            fix_obs_steps=True,
            action_visible=False
        )
        self.normalizer = LinearNormalizer()
        self.horizon = horizon
        self.obs_feature_dim = obs_feature_dim
        self.action_dim = action_dim
        self.action2d_dim = action2d_dim
        self.n_action_steps = n_action_steps
        self.n_obs_steps = n_obs_steps
        self.obs_as_global_cond = obs_as_global_cond
        self.kwargs = kwargs
        self.invalid_action = 0

        if num_inference_steps is None:
            num_inference_steps = noise_scheduler.config.num_train_timesteps
        self.num_inference_steps = num_inference_steps

        print("Diffusion params: %e" % sum(p.numel() for p in self.model.parameters()))
        print("Diffusion 2D params: %e" % sum(p.numel() for p in self.model_2d.parameters()))
        print("Vision params: %e" % sum(p.numel() for p in self.obs_encoder.parameters()))
    
    # ========= inference  ============
    def conditional_sample(self, 
            condition_data, condition_mask,
            local_cond=None, global_cond=None,
            generator=None,
            # keyword arguments to scheduler.step
            **kwargs
            ):
        model = self.model
        scheduler = self.noise_scheduler

        trajectory = torch.randn(
            size=condition_data.shape, 
            dtype=condition_data.dtype,
            device=condition_data.device,
            generator=generator)
    
        # set step values
        scheduler.set_timesteps(self.num_inference_steps)

        for t in scheduler.timesteps:
            # 1. apply conditioning
            trajectory[condition_mask] = condition_data[condition_mask]

            # 2. predict model output
            model_output = model(trajectory, t, 
                local_cond=local_cond, global_cond=global_cond)

            # 3. compute previous image: x_t -> x_t-1
            trajectory = scheduler.step(
                model_output, t, trajectory, 
                generator=generator,
                **kwargs
                ).prev_sample
        
        # finally make sure conditioning is enforced
        trajectory[condition_mask] = condition_data[condition_mask]        

        return trajectory

    def extract_pcd_heatmap(self, obs_dict: Dict[str, torch.Tensor],):
        """
        obs_dict: must include "obs" key
        result: must include "action" key
        """
        assert 'past_action' not in obs_dict # not implemented yet
        # normalize input
        nobs = self.normalizer.normalize(obs_dict)
        value = next(iter(nobs.values()))
        B, To = value.shape[:2]
        T = self.horizon
        Da = self.action_dim
        Do = self.obs_feature_dim
        To = self.n_obs_steps

        # build input
        device = self.device
        dtype = self.dtype

        # handle different ways of passing observation
        local_cond = None
        global_cond = None
        this_nobs = dict_apply(nobs, lambda x: x[:,:To,...].reshape(-1,*x.shape[2:]))
        nobs_features = self.obs_encoder(this_nobs)
        cam_pn = self.obs_encoder.obs_nets['d3fields'].nets
        pn_feats, pn_heatmap = cam_pn(this_nobs['d3fields'])
        
        return pn_heatmap
        

    def predict_action(self, obs_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        obs_dict: must include "obs" key
        result: must include "action" key
        """
        assert 'past_action' not in obs_dict # not implemented yet
        # normalize input
        nobs = self.normalizer.normalize(obs_dict)
        value = next(iter(nobs.values()))
        B, To = value.shape[:2]
        T = self.horizon
        Da = self.action_dim
        Do = self.obs_feature_dim
        To = self.n_obs_steps

        # build input
        device = self.device
        dtype = self.dtype

        # handle different ways of passing observation
        local_cond = None
        global_cond = None
        if self.obs_as_global_cond:
            # condition through global feature
            this_nobs = dict_apply(nobs, lambda x: x[:,:To,...].reshape(-1,*x.shape[2:]))
            nobs_features = self.obs_encoder(this_nobs)
            # reshape back to B, Do
            global_cond = nobs_features.reshape(B, -1)
            # empty data for action
            cond_data = torch.zeros(size=(B, T, Da), device=device, dtype=dtype)
            cond_mask = torch.zeros_like(cond_data, dtype=torch.bool)
        else:
            # condition through impainting
            this_nobs = dict_apply(nobs, lambda x: x[:,:To,...].reshape(-1,*x.shape[2:]))
            nobs_features = self.obs_encoder(this_nobs)
            # reshape back to B, To, Do
            nobs_features = nobs_features.reshape(B, To, -1)
            cond_data = torch.zeros(size=(B, T, Da+Do), device=device, dtype=dtype)
            cond_mask = torch.zeros_like(cond_data, dtype=torch.bool)
            cond_data[:,:To,Da:] = nobs_features
            cond_mask[:,:To,Da:] = True

        # run sampling
        nsample = self.conditional_sample(
            cond_data, 
            cond_mask,
            local_cond=local_cond,
            global_cond=global_cond,
            **self.kwargs)
        
        # unnormalize prediction
        naction_pred = nsample[...,:Da]
        action_pred = self.normalizer['action'].unnormalize(naction_pred)

        # get action
        start = To - 1
        end = start + self.n_action_steps
        action = action_pred[:,start:end]
        
        result = {
            'action': action,
            'action_pred': action_pred
        }
        return result

    # ========= training  ============
    def set_normalizer(self, normalizer: LinearNormalizer):
        self.normalizer.load_state_dict(normalizer.state_dict())
        # # Ensure action2d normalizer is initialized if action2d exists
        # if 'action2d' not in self.normalizer:
        #     self.normalizer['action2d'] = LinearNormalizer()

    def compute_loss(self, batch):
        # normalize input
        assert 'valid_mask' not in batch
        nobs = self.normalizer.normalize(batch['obs'])
        batch_size = batch['action'].shape[0]
        horizon = batch['action'].shape[1]
        
        # if not isinstance(self.invalid_action, torch.Tensor):
        #     self.invalid_action = torch.tensor(
        #         [0., 0., 0., 1., 0., 0., 0., 1., 0., 0.],
        #         device=batch['action'].device, dtype=batch['action'].dtype
        #     )
        # action_valid = ~((batch['action'] == self.invalid_action).all(-1).all(1))  # [B] bool
        # assert ~action_valid.any(), "all trajs must be invalid during 2d pretrain"

        # Detect invalid trajectories (all zeros) for action and action2d
        # A trajectory is invalid if all values are zero
        action_valid = (batch['action'].abs().sum(dim=(1, 2)) > 0)  # [B]
        action2d_valid = (batch['action2d'].abs().sum(dim=(1, 2)) > 0)  # [B]
        
        # Encode observations once (shared between both heads)
        if self.obs_as_global_cond:
            # reshape B, T, ... to B*T
            this_nobs = dict_apply(nobs, 
                lambda x: x[:,:self.n_obs_steps,...].reshape(-1,*x.shape[2:]))
            nobs_features = self.obs_encoder(this_nobs)
            # reshape back to B, Do
            global_cond = nobs_features.reshape(batch_size, -1)
        else:
            # reshape B, T, ... to B*T
            this_nobs = dict_apply(nobs, lambda x: x.reshape(-1, *x.shape[2:]))
            nobs_features = self.obs_encoder(this_nobs)
            # reshape back to B, T, Do
            nobs_features = nobs_features.reshape(batch_size, horizon, -1)
        
        # Compute loss for action
        loss_total = 0.0
        loss_action = 0.0
        loss_action2d = 0.0
        num_valid_heads = 0
        
        if action_valid.any():
            nactions = self.normalizer['action'].normalize(batch['action'])
            
            trajectory = nactions
            cond_data = trajectory
            local_cond = None
            if self.obs_as_global_cond:
                pass  # global_cond already computed
            else:
                cond_data = torch.cat([nactions, nobs_features], dim=-1)
                trajectory = cond_data.detach()

            # generate impainting mask
            condition_mask = self.mask_generator(trajectory.shape)

            # Sample noise
            noise = torch.randn(trajectory.shape, device=trajectory.device)
            bsz = trajectory.shape[0]
            timesteps = torch.randint(
                0, self.noise_scheduler.config.num_train_timesteps,
                (bsz,), device=trajectory.device
            ).long()
            noisy_trajectory = self.noise_scheduler.add_noise(
                trajectory, noise, timesteps)
            
            # compute loss mask
            loss_mask = ~condition_mask

            # apply conditioning
            noisy_trajectory[condition_mask] = cond_data[condition_mask]
            
            # Predict the noise residual
            pred = self.model(noisy_trajectory, timesteps, 
                local_cond=local_cond, global_cond=global_cond if self.obs_as_global_cond else None)

            pred_type = self.noise_scheduler.config.prediction_type 
            if pred_type == 'epsilon':
                target = noise
            elif pred_type == 'sample':
                target = trajectory
            else:
                raise ValueError(f"Unsupported prediction type {pred_type}")

            loss_action = F.mse_loss(pred, target, reduction='none')
            loss_action = loss_action * loss_mask.type(loss_action.dtype)
            # Reshape to [B, T*D] and mask invalid trajectories
            loss_action = reduce(loss_action, 'b ... -> b (...)', 'mean')  # [B, 240]
            loss_action = loss_action * action_valid.float()[:, None]  # [B, 240]
            TD_shape = loss_action.shape[1]
            loss_action = loss_action.sum() / action_valid.sum().clamp(min=1) / TD_shape
            loss_total = loss_action
            num_valid_heads += 1
        
        # Compute loss for action2d
        if action2d_valid.any():
            nactions2d = self.normalizer['action2d'].normalize(batch['action2d'])
            
            trajectory_2d = nactions2d
            cond_data_2d = trajectory_2d
            local_cond_2d = None
            if self.obs_as_global_cond:
                pass  # global_cond already computed
            else:
                cond_data_2d = torch.cat([nactions2d, nobs_features], dim=-1)
                trajectory_2d = cond_data_2d.detach()

            # generate impainting mask
            condition_mask_2d = self.mask_generator_2d(trajectory_2d.shape)

            # Sample noise
            noise_2d = torch.randn(trajectory_2d.shape, device=trajectory_2d.device)
            bsz = trajectory_2d.shape[0]
            timesteps_2d = torch.randint(
                0, self.noise_scheduler.config.num_train_timesteps,
                (bsz,), device=trajectory_2d.device
            ).long()
            noisy_trajectory_2d = self.noise_scheduler.add_noise(
                trajectory_2d, noise_2d, timesteps_2d)
            
            # compute loss mask
            loss_mask_2d = ~condition_mask_2d

            # apply conditioning
            noisy_trajectory_2d[condition_mask_2d] = cond_data_2d[condition_mask_2d]
            
            # Predict the noise residual
            pred_2d = self.model_2d(noisy_trajectory_2d, timesteps_2d, 
                local_cond=local_cond_2d, global_cond=global_cond if self.obs_as_global_cond else None)

            pred_type = self.noise_scheduler.config.prediction_type 
            if pred_type == 'epsilon':
                target_2d = noise_2d
            elif pred_type == 'sample':
                target_2d = trajectory_2d
            else:
                raise ValueError(f"Unsupported prediction type {pred_type}")

            loss_action2d = F.mse_loss(pred_2d, target_2d, reduction='none')
            loss_action2d = loss_action2d * loss_mask_2d.type(loss_action2d.dtype)
            # Reshape to [B] and mask invalid trajectories
            loss_action2d = reduce(loss_action2d, 'b ... -> b (...)', 'mean')  # [B, 48]
            loss_action2d = loss_action2d * action2d_valid.float()[:, None]  # [B, 48]
            TD_shape_2d = loss_action2d.shape[1]
            loss_action2d = loss_action2d.sum() / action2d_valid.sum().clamp(min=1) / TD_shape_2d

            if num_valid_heads > 0:
                loss_total = 1.0 * loss_total + 0.1 * loss_action2d                
            else:
                loss_total = loss_action2d
            num_valid_heads += 1
        
        # # Average losses if both heads are present
        # if num_valid_heads > 1:
        #     loss_total = loss_total / num_valid_heads
        
        return {
            'loss': loss_total,
            'loss_action': loss_action,
            'loss_action2d': loss_action2d
        } 
