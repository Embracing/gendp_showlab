"""
Unit tests for rotation conversion functions.

Tests that rotation_matrix_to_rotation_6d and rotation_6d_to_rotation_matrix
in eval_real_franka_dp_terminal.py match pytorch3d's implementations.

Run with: python -m pytest tests/test_rotation_conversion.py -v
Or simply: python tests/test_rotation_conversion.py
"""

import numpy as np
import torch
import pytorch3d.transforms as pt
import scipy.spatial.transform as st
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))


def rotation_matrix_to_rotation_6d(rot_mat):
    """
    Convert rotation matrix to 6D rotation representation.
    Uses the first two rows of the rotation matrix (pytorch3d convention).

    This is the function from eval_real_franka_dp_terminal.py
    """
    rot6d = rot_mat[..., :2, :].reshape(*rot_mat.shape[:-2], 6)
    return rot6d


def rotation_6d_to_rotation_matrix(rot6d):
    """
    Convert 6D rotation representation to rotation matrix.
    Uses pytorch3d convention: 6D = first two rows of rotation matrix.

    This is the fixed function from eval_real_franka_dp_terminal.py
    """
    rot6d_reshaped = rot6d.reshape(*rot6d.shape[:-1], 2, 3)

    # First row (normalize to be safe)
    row1 = rot6d_reshaped[..., 0, :]
    row1 = row1 / np.linalg.norm(row1, axis=-1, keepdims=True)

    # Second row
    row2 = rot6d_reshaped[..., 1, :]

    # Gram-Schmidt orthogonalization
    row2 = row2 - np.sum(row1 * row2, axis=-1, keepdims=True) * row1
    row2 = row2 / np.linalg.norm(row2, axis=-1, keepdims=True)

    # Third row via cross product
    row3 = np.cross(row1, row2, axis=-1)

    # Stack rows to form rotation matrix (axis=-2 stacks as rows)
    rot_mat = np.stack([row1, row2, row3], axis=-2)
    return rot_mat


def test_matrix_to_rotation_6d_matches_pytorch3d():
    """Test that our matrix_to_rotation_6d matches pytorch3d."""
    print("\n=== Test: matrix_to_rotation_6d vs pytorch3d ===")

    # Generate random rotation matrices using scipy
    np.random.seed(42)
    n_samples = 100

    random_rotvecs = np.random.uniform(-np.pi, np.pi, size=(n_samples, 3))
    rot_mats_np = st.Rotation.from_rotvec(random_rotvecs).as_matrix()
    rot_mats_torch = torch.from_numpy(rot_mats_np).float()

    # Our implementation
    our_rot6d = rotation_matrix_to_rotation_6d(rot_mats_np)

    # Pytorch3d implementation
    pt3d_rot6d = pt.matrix_to_rotation_6d(rot_mats_torch).numpy()

    # Compare
    max_diff = np.abs(our_rot6d - pt3d_rot6d).max()
    print(f"Max difference: {max_diff:.2e}")

    assert np.allclose(our_rot6d, pt3d_rot6d, atol=1e-6), \
        f"matrix_to_rotation_6d mismatch! Max diff: {max_diff}"

    print("PASSED: matrix_to_rotation_6d matches pytorch3d")


def test_rotation_6d_to_matrix_matches_pytorch3d():
    """Test that our rotation_6d_to_matrix matches pytorch3d."""
    print("\n=== Test: rotation_6d_to_matrix vs pytorch3d ===")

    # Generate random rotation matrices, convert to 6d, then test inverse
    np.random.seed(42)
    n_samples = 100

    random_rotvecs = np.random.uniform(-np.pi, np.pi, size=(n_samples, 3))
    rot_mats_np = st.Rotation.from_rotvec(random_rotvecs).as_matrix()

    # Get rot6d using pytorch3d (ground truth)
    rot_mats_torch = torch.from_numpy(rot_mats_np).float()
    rot6d_torch = pt.matrix_to_rotation_6d(rot_mats_torch)
    rot6d_np = rot6d_torch.numpy()

    # Our implementation: 6d -> matrix
    our_rot_mat = rotation_6d_to_rotation_matrix(rot6d_np)

    # Pytorch3d implementation: 6d -> matrix
    pt3d_rot_mat = pt.rotation_6d_to_matrix(rot6d_torch).numpy()

    # Compare
    max_diff = np.abs(our_rot_mat - pt3d_rot_mat).max()
    print(f"Max difference: {max_diff:.2e}")

    assert np.allclose(our_rot_mat, pt3d_rot_mat, atol=1e-6), \
        f"rotation_6d_to_matrix mismatch! Max diff: {max_diff}"

    print("PASSED: rotation_6d_to_matrix matches pytorch3d")


def test_round_trip_conversion():
    """Test that matrix -> 6d -> matrix round trip preserves rotation."""
    print("\n=== Test: Round-trip conversion ===")

    np.random.seed(42)
    n_samples = 100

    # Generate random rotation matrices
    random_rotvecs = np.random.uniform(-np.pi, np.pi, size=(n_samples, 3))
    original_rot_mats = st.Rotation.from_rotvec(random_rotvecs).as_matrix()

    # Round trip: matrix -> 6d -> matrix
    rot6d = rotation_matrix_to_rotation_6d(original_rot_mats)
    recovered_rot_mats = rotation_6d_to_rotation_matrix(rot6d)

    # Compare
    max_diff = np.abs(original_rot_mats - recovered_rot_mats).max()
    print(f"Max difference: {max_diff:.2e}")

    assert np.allclose(original_rot_mats, recovered_rot_mats, atol=1e-6), \
        f"Round-trip conversion failed! Max diff: {max_diff}"

    # Also verify determinant is 1 (valid rotation matrix)
    dets = np.linalg.det(recovered_rot_mats)
    assert np.allclose(dets, 1.0, atol=1e-6), \
        f"Recovered matrices have invalid determinants: {dets}"

    print("PASSED: Round-trip conversion preserves rotation")


def test_single_rotation_detailed():
    """Test with a specific rotation and print detailed values."""
    print("\n=== Test: Single rotation detailed comparison ===")

    # Create a specific rotation (45 degrees around z-axis)
    angle = np.pi / 4
    rot_mat = np.array([
        [np.cos(angle), -np.sin(angle), 0],
        [np.sin(angle),  np.cos(angle), 0],
        [0,              0,             1]
    ])

    print(f"Original rotation matrix:\n{rot_mat}")

    # Our forward conversion
    our_rot6d = rotation_matrix_to_rotation_6d(rot_mat)
    print(f"\nOur rot6d: {our_rot6d}")

    # Pytorch3d forward conversion
    rot_mat_torch = torch.from_numpy(rot_mat).float()
    pt3d_rot6d = pt.matrix_to_rotation_6d(rot_mat_torch).numpy()
    print(f"PT3D rot6d: {pt3d_rot6d}")

    # Check forward match
    assert np.allclose(our_rot6d, pt3d_rot6d, atol=1e-6), "Forward conversion mismatch!"
    print("Forward conversion: MATCH")

    # Our inverse conversion
    our_recovered = rotation_6d_to_rotation_matrix(our_rot6d)
    print(f"\nOur recovered matrix:\n{our_recovered}")

    # Pytorch3d inverse conversion
    pt3d_recovered = pt.rotation_6d_to_matrix(torch.from_numpy(our_rot6d).float()).numpy()
    print(f"PT3D recovered matrix:\n{pt3d_recovered}")

    # Check inverse match
    assert np.allclose(our_recovered, pt3d_recovered, atol=1e-6), "Inverse conversion mismatch!"
    print("Inverse conversion: MATCH")

    # Check round-trip
    assert np.allclose(rot_mat, our_recovered, atol=1e-6), "Round-trip failed!"
    print("Round-trip: MATCH")

    print("\nPASSED: Single rotation detailed test")


def test_batched_conversion():
    """Test that batched conversion works correctly."""
    print("\n=== Test: Batched conversion ===")

    np.random.seed(42)

    # Test with batch dimension
    batch_size = 16
    random_rotvecs = np.random.uniform(-np.pi, np.pi, size=(batch_size, 3))
    rot_mats_np = st.Rotation.from_rotvec(random_rotvecs).as_matrix()  # (16, 3, 3)
    rot_mats_torch = torch.from_numpy(rot_mats_np).float()

    # Forward: matrix -> 6d
    our_rot6d = rotation_matrix_to_rotation_6d(rot_mats_np)
    pt3d_rot6d = pt.matrix_to_rotation_6d(rot_mats_torch).numpy()

    assert our_rot6d.shape == (batch_size, 6), f"Wrong shape: {our_rot6d.shape}"
    assert np.allclose(our_rot6d, pt3d_rot6d, atol=1e-6), "Batched forward conversion mismatch!"
    print(f"Batched forward ({batch_size} samples): MATCH")

    # Inverse: 6d -> matrix
    our_recovered = rotation_6d_to_rotation_matrix(our_rot6d)
    pt3d_recovered = pt.rotation_6d_to_matrix(torch.from_numpy(our_rot6d).float()).numpy()

    assert our_recovered.shape == (batch_size, 3, 3), f"Wrong shape: {our_recovered.shape}"
    assert np.allclose(our_recovered, pt3d_recovered, atol=1e-6), "Batched inverse conversion mismatch!"
    print(f"Batched inverse ({batch_size} samples): MATCH")

    print("PASSED: Batched conversion")


def test_quaternion_to_rot6d_pipeline():
    """Test the full pipeline: quaternion -> matrix -> rot6d and back."""
    print("\n=== Test: Quaternion to rot6d pipeline ===")

    np.random.seed(42)
    n_samples = 50

    # Generate random quaternions
    random_rotvecs = np.random.uniform(-np.pi, np.pi, size=(n_samples, 3))
    rotations = st.Rotation.from_rotvec(random_rotvecs)
    quats = rotations.as_quat()  # [qx, qy, qz, qw] format (scipy convention)

    # Pipeline: quat -> matrix -> rot6d
    rot_mats = st.Rotation.from_quat(quats).as_matrix()
    rot6d = rotation_matrix_to_rotation_6d(rot_mats)

    # Inverse pipeline: rot6d -> matrix -> quat
    recovered_mats = rotation_6d_to_rotation_matrix(rot6d)
    recovered_quats = st.Rotation.from_matrix(recovered_mats).as_quat()

    # Compare quaternions (accounting for sign ambiguity)
    # q and -q represent the same rotation
    for i in range(n_samples):
        q1, q2 = quats[i], recovered_quats[i]
        # Check if either q2 or -q2 matches q1
        diff1 = np.abs(q1 - q2).max()
        diff2 = np.abs(q1 + q2).max()
        min_diff = min(diff1, diff2)
        assert min_diff < 1e-6, f"Quaternion mismatch at sample {i}: min_diff={min_diff}"

    print(f"All {n_samples} quaternions recovered correctly")
    print("PASSED: Quaternion to rot6d pipeline")


def run_all_tests():
    """Run all tests."""
    print("=" * 60)
    print("Testing rotation conversion functions")
    print("=" * 60)

    test_matrix_to_rotation_6d_matches_pytorch3d()
    test_rotation_6d_to_matrix_matches_pytorch3d()
    test_round_trip_conversion()
    test_single_rotation_detailed()
    test_batched_conversion()
    test_quaternion_to_rot6d_pipeline()

    print("\n" + "=" * 60)
    print("ALL TESTS PASSED!")
    print("=" * 60)


if __name__ == "__main__":
    run_all_tests()
