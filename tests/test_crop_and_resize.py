import importlib.util
import os
from pathlib import Path
import numpy as np
import pytest

# Import the module by path to access crop_and_resize_frames_and_joints
module_path = Path(__file__).resolve().parents[1] / "scripts" / "write_joint2d3d_data_2d.py"
spec = importlib.util.spec_from_file_location("write_joint2d3d", str(module_path))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

crop_and_resize = mod.crop_and_resize_frames_and_joints


def compute_expected(joints, src_h=708, src_w=1280, out_h=480, out_w=640):
    target_aspect = out_w / out_h
    src_aspect = src_w / src_h
    if src_aspect > target_aspect:
        new_w = int(round(target_aspect * src_h))
        new_h = src_h
        crop_x0 = (src_w - new_w) // 2
        crop_y0 = 0
    else:
        new_w = src_w
        new_h = int(round(src_w / target_aspect))
        crop_x0 = 0
        crop_y0 = (src_h - new_h) // 2
    sx = out_w / new_w
    sy = out_h / new_h

    exp = joints.copy().astype(np.float32)
    exp[:, 0] = (exp[:, 0] - crop_x0) * sx
    exp[:, 1] = (exp[:, 1] - crop_y0) * sy
    exp[:, 0] = np.clip(exp[:, 0], 0, out_w - 1)
    exp[:, 1] = np.clip(exp[:, 1], 0, out_h - 1)
    return exp


def make_frames(T=1, h=708, w=1280):
    return [np.zeros((h, w, 3), dtype=np.uint8) for _ in range(T)]


def test_resize_and_transform_center_and_edges():
    T = 3
    frames = make_frames(T=T)
    src_h, src_w = 708, 1280

    # compute crop params (same as function's logic)
    target_aspect = 640 / 480
    src_aspect = src_w / src_h
    assert src_aspect > target_aspect
    # points: left edge of crop, right edge of crop, center
    # calculate crop_x0 and new_w for constructing points
    new_w = int(round(target_aspect * src_h))
    crop_x0 = (src_w - new_w) // 2

    pts = np.array([
        [crop_x0, 0],  # left-top of crop
        [crop_x0 + new_w - 1, src_h - 1],  # right-bottom of crop
        [src_w // 2, src_h // 2],  # center of original
    ], dtype=np.float32)

    resized_frames, resized_joints = crop_and_resize(frames, pts, out_h=480, out_w=640)

    # shape and dtype checks
    assert resized_frames.shape == (T, 480, 640, 3)
    assert resized_frames.dtype == np.uint8
    assert resized_joints.shape == (3, 2)

    # expected coords
    expected = compute_expected(pts, src_h=src_h, src_w=src_w, out_h=480, out_w=640)
    assert np.allclose(resized_joints, expected, atol=1e-3)


def test_clamping_outside_crop():
    T = 2
    frames = make_frames(T=T)
    # point well outside left and top
    pts = np.array([
        [0, 0],      # far left-top -> should clamp to 0,0
        [1279, 707], # far right-bottom -> should clamp near 639,479
    ], dtype=np.float32)

    _, resized_joints = crop_and_resize(frames, pts, out_h=480, out_w=640)
    assert resized_joints[0, 0] == pytest.approx(0.0, abs=1e-3)
    assert resized_joints[0, 1] == pytest.approx(0.0, abs=1e-3)
    assert 0 <= resized_joints[1, 0] <= 639
    assert 0 <= resized_joints[1, 1] <= 479
