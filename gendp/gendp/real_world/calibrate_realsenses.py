import time
import argparse

from gendp.real_world.multi_realsense import MultiRealsense
# from multi_realsense import MultiRealsense

def calibrate_all(rows, cols, checker_width, marker_width):
    with MultiRealsense(
        put_downsample=False,
        enable_color=True,
        enable_depth=True,
        enable_infrared=False,
        verbose=False,
        resolution=(640, 480),
        ) as realsense:
        while True:
            realsense.set_exposure(exposure=100, gain=16)
            realsense.calibrate_extrinsics(visualize=True, board_size=(cols,rows), squareLength=checker_width, markerLength=marker_width)
            time.sleep(0.1)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--rows', type=int, default=8)
    parser.add_argument('--cols', type=int, default=10)
    parser.add_argument('--checker_width', type=float, default=0.145)
    parser.add_argument('--marker_width', type=float, default=0.107)
    
    args = parser.parse_args()
    calibrate_all(args.rows, args.cols, args.checker_width, args.marker_width)
