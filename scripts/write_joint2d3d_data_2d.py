import h5py
import numpy as np
import glob
import os
from pathlib import Path
from tqdm import tqdm
import cv2

# Find all .hdf5 files in the directory
template_hdf5_file = "data/showlab_real_3d/cup/0109/5_grids/episode_0.hdf5"
demo_name = "showlab_realrobot_2d_1"
save_dir = Path(f"data/showlab_real_joint_2d_3d/2d/cup/")
save_dir.mkdir(parents=True, exist_ok=True)

def read_video_frames(video_path, max_frames=None):
    """
    Read all frames from a given mp4 video using OpenCV.

    Args:
        video_path (str or Path): Path to the input video file.
        max_frames (int, optional): Maximum number of frames to read (for sampling or debugging).
    
    Returns:
        list[np.ndarray]: A list of frames in RGB format.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    frames = []
    while True:
        ok, frame_bgr = cap.read()
        if not ok:
            break
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        frames.append(frame_rgb)
        if max_frames is not None and len(frames) >= max_frames:
            break

    cap.release()
    return frames


def crop_and_resize_frames_and_joints(frames, joints2d, out_h=480, out_w=640):
    """
    Center-crop frames to match target aspect ratio and resize to (out_h, out_w).
    Adjust joint_2d coordinates accordingly.

    Args:
        frames: list of np.ndarray (H, W, 3) in RGB
        joints2d: np.ndarray (T, 2) with (x, y) pixel coordinates
    Returns:
        resized_frames: np.ndarray (T, out_h, out_w, 3) uint8
        resized_joints: np.ndarray (T, 2) float32
    """
    if len(frames) == 0:
        return np.empty((0, out_h, out_w, 3), dtype=np.uint8), np.empty((0, 2), dtype=np.float32)

    src_h, src_w = frames[0].shape[:2]
    target_aspect = out_w / out_h
    src_aspect = src_w / src_h

    if src_aspect > target_aspect:
        # source is wider -> crop width
        new_w = int(round(target_aspect * src_h))
        new_h = src_h
        crop_x0 = (src_w - new_w) // 2
        crop_y0 = 0
    else:
        # source is taller -> crop height
        new_w = src_w
        new_h = int(round(src_w / target_aspect))
        crop_x0 = 0
        crop_y0 = (src_h - new_h) // 2

    sx = out_w / new_w
    sy = out_h / new_h

    resized = []
    for frame in frames:
        crop = frame[crop_y0:crop_y0+new_h, crop_x0:crop_x0+new_w]
        resized_frame = cv2.resize(crop, (out_w, out_h), interpolation=cv2.INTER_AREA)
        resized.append(resized_frame)
    resized_frames = np.stack(resized).astype(np.uint8)

    # transform joints: assume joints[:,0]=x, joints[:,1]=y
    joints = joints2d.copy().astype(np.float32)
    joints[:, 0] = (joints[:, 0] - crop_x0) * sx
    joints[:, 1] = (joints[:, 1] - crop_y0) * sy
    joints[:, 0] = np.clip(joints[:, 0], 0, out_w - 1)
    joints[:, 1] = np.clip(joints[:, 1], 0, out_h - 1)

    return resized_frames, joints


for video_id in tqdm(range(1), desc="videos"):
    side = "left"
    path = f'/storage/cihai/Code/phantom/data/processed/{demo_name}/{video_id}/hand_processor/hand_data_{side}.npz'
    data = np.load(path, allow_pickle=True)
    kpts_2d = data['kpts_2d']  # [T, 21, 2]

    video_path = f'data/showlab_real_2d_1_converted/video_L.{video_id}.mp4'
    # video_path = f'/storage/cihai/Code/phantom/data/processed/showlab_realrobot_2d_1/{video_id}/video_L.mp4'
    all_frames = read_video_frames(video_path, max_frames=None)  # test read video
    assert len(all_frames) == kpts_2d.shape[0], f"Mismatch in number of frames: {len(all_frames)} vs {kpts_2d.shape[0]}"

    mid_points = (kpts_2d[:, 4, :] + kpts_2d[:, 8, :]) / 2.0  # use the mid point of index tip and thumb tip

    save_hdf5_path = save_dir / f"episode_{video_id}.hdf5"

    # Create joint_2d from mid_points
    joint_2d = mid_points  # transform

    with h5py.File(save_hdf5_path, "w") as f:
        # Create observations and images groups
        obs = f.create_group("observations")
        imgs = obs.create_group("images")

        # Crop/resize frames and transform joint_2d to new resolution
        frames_arr, joint_2d = crop_and_resize_frames_and_joints(all_frames, joint_2d, out_h=480, out_w=640)
        T = frames_arr.shape[0]
        print(f"  resized frames shape: {frames_arr.shape}, joint_2d shape: {joint_2d.shape}")

        # Create camera_front_color dataset
        imgs.create_dataset(
            "camera_front_color",
            data=frames_arr,
            dtype=np.uint8,
            compression="gzip",
            chunks=(1, frames_arr.shape[1], frames_arr.shape[2], 3)
        )
        print(f"  ✓ Added camera_front_color with shape {frames_arr.shape}")

        # Create joint_2d dataset
        obs.create_dataset(
            "joint_2d",
            data=joint_2d.astype(np.float32),
            dtype=np.float32,
            compression=None
        )
        print(f"  ✓ Added joint_2d with shape {joint_2d.shape}")

        # Create zero-filled top-level arrays matching T
        f.create_dataset("joint_action", data=np.zeros((T,), dtype=np.float32), dtype=np.float32)
        f.create_dataset("stage", data=np.zeros((T,), dtype=np.float32), dtype=np.float32)
        f.create_dataset("timestamp", data=np.zeros((T,), dtype=np.float64), dtype=np.float64)
        print(f"  ✓ Added top-level zero arrays: joint_action, stage, timestamp (length {T})")

        # Create zero-filled observation arrays matching T
        obs.create_dataset("ee_pose", data=np.zeros((T, 8), dtype=np.float32), dtype=np.float32)
        obs.create_dataset("full_joint_pos", data=np.zeros((T, 9), dtype=np.float32), dtype=np.float32)
        obs.create_dataset("joint_pos", data=np.zeros((T, 9), dtype=np.float32), dtype=np.float32)
        obs.create_dataset("joint_vel", data=np.zeros((T, 9), dtype=np.float32), dtype=np.float32)
        obs.create_dataset("robot_base_pose_in_world", data=np.zeros((T, 4, 4), dtype=np.float32), dtype=np.float32)
        print(f"  ✓ Added observation zero arrays with shapes: ee_pose {(T,8)}, full_joint_pos {(T,9)}, joint_pos {(T,9)}, joint_vel {(T,9)}, robot_base_pose_in_world {(T,4,4)}")

print("\nDone!")