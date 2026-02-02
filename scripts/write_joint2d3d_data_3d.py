import h5py
import numpy as np
import glob
import os
from pathlib import Path

# Find all .hdf5 files in the directory
data_dir = "data/showlab_real_joint_2d_3d/cup"
hdf5_files = sorted(glob.glob(os.path.join(data_dir, "*.hdf5")))

print(f"Found {len(hdf5_files)} HDF5 files in {data_dir}")

for file_path in hdf5_files:
    print(f"\nProcessing {Path(file_path).name}...")
    
    try:
        with h5py.File(file_path, "r+") as f:
            # Get the length T from observations/ee_pose
            ee_pose = f["observations"]["ee_pose"]
            T = ee_pose.shape[0]
            print(f"  ee_pose shape: {ee_pose.shape}")
            
            # Create zero array of shape [T, 2]
            joint_2d = np.zeros((T, 2), dtype=np.float32)
            
            # Check if joint_2d already exists
            if "joint_2d" in f["observations"]:
                print(f"  joint_2d already exists, skipping...")
                continue
            
            # Add the zero array to observations
            f["observations"].create_dataset(
                "joint_2d",
                data=joint_2d,
                dtype=np.float32,
                compression=None
            )
            print(f"  ✓ Added joint_2d with shape {joint_2d.shape}")
            
    except Exception as e:
        print(f"  ✗ Error processing {file_path}: {e}")

print("\nDone!")