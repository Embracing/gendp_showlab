# %%
import h5py
import matplotlib.pyplot as plt

# path = "data/pick_n_place_mug_clean/episode_0.hdf5"
path = "data/showlab_real_joint_2d_3d/2d/cup/episode_0.hdf5"  # no left camera
# path = "data/showlab_real_joint_2d_3d/3d/cup/5_grids/episode_0.hdf5"
# path = "data/showlab_real_joint_2d_3d/joint/cup/10trajs/episode_0.hdf5"  # no left camera

with h5py.File(path, "r") as f:
    print(f.keys())
    for key in f.keys():
        print(key,f[key])
    
    # print("joint_2d:", f["joint_2d"][0, :])
    
    # observations is a group, how to access its keys?
    observations = f["observations"]
    print(observations.keys())
    for key in observations.keys():
        print(key, observations[key])

    # # observations/ee_pose   267, 8
    # # observations/full_joint_pos   267, 9
    # # observations/joint_pos, (267, 9)
    # # observatoins/joint_vel, (267, 9)
    # # observations/robot_base_pose_in_world, (267, 4, 4),

    # print(observations['ee_pose'].shape)
    print(observations['ee_pose'][:5, :])
    print("--------------------")
    print(observations['joint_2d'][:5, :])
    # # print(observations['ee_pose'][1])
    # print(observations['joint_pos'][0])
    # print(observations['joint_pos'][1])

    images = f["observations"]["images"]  # ['camera_front_color', 'camera_left_color', 'camera_wrist_color']
    for key in images.keys():
        print(key, images[key].shape)  # (267, 480, 640, 3)

    frame_idx = 0  # choose timestep
    # left_img = images["camera_left_color"][frame_idx]
    front_img = images["camera_front_color"][frame_idx]


# %%

plt.figure(figsize=(6, 4))
plt.imshow(front_img)
plt.title(f"Front Camera | Frame {frame_idx}")
plt.axis("off")
plt.tight_layout()
plt.show()

# %%
plt.imshow(left_img)