#!/usr/bin/env python3
"""
Classical visual servoing demo for pick and place task.
Uses HSV blob detection to pick up a mug and place it on a coaster.
"""

import os
import sys
import time
import argparse
import numpy as np
import cv2
from multiprocessing.managers import SharedMemoryManager

from gendp.real_world.franka_interpolation_controller import FrankaInterpolationController
from gendp.real_world.multi_realsense import MultiRealsense
from gendp.real_world.single_realsense import SingleRealsense
from gendp.real_world.visual_servoing_utils import (
    HSVBlobDetector,
    HSVTuner,
    compute_control_command,
    is_aligned,
    is_mug_grasped,
    is_coaster_surrounding_mug,
    pose_quat_to_euler,
    PRESET_HSV_RANGES
)


# ============================================================================
# CONFIGURATION MACROS - Adjust these parameters for your setup
# ============================================================================

# Robot Configuration
ROBOT_IP = '192.168.1.112'
ROBOT_PORT = 4242
CAMERA_SERIAL = 218622273043  # None = auto-detect first available camera

# Initial Joint Positions (set to None to skip initialization)
INIT_JOINTS = np.array([0.04121858, -0.4189759,  -0.04065841, -2.6204581,  -0.0326304,   2.156038,  0.86433196])
# INIT_JOINTS = None  # Uncomment to skip joint initialization

# Home EE Pose (safe resting position)
# Robot will return to this pose on startup and when 'h' is pressed
HOME_POSE = np.array([0.4,  0,  0.4, 3.14,  0,   -0.75, 0.08])

# Task Parameters (all in meters)
# Pick hover pose - Set absolute XYZ coordinates or use None for dynamic positioning
# If X/Y are None, the robot will maintain its current X/Y when moving to pick hover Z
PICK_HOVER_X = 0.55      # X position for hovering over pick area (None = keep current)
PICK_HOVER_Y = -0.03      # Y position for hovering over pick area (None = keep current)
PICK_HOVER_Z = 0.34      # Z height for hovering over pick area
PICK_PREGRASP_Z = 0.22   # Z height for pre-grasp alignment (aligns XY before final descent)
PICK_GRASP_Z = 0.185      # Z height for grasping the mug

# Place hover pose - Set absolute XYZ coordinates or use offsets from pick position
# If X/Y are None, the robot will use PLACE_OFFSET_X/Y relative to the pick position
# If X/Y are set, the robot will move to those absolute coordinates
PLACE_HOVER_X = 0.55     # X position for hovering over place area (None = use offset)
PLACE_HOVER_Y = 0.22     # Y position for hovering over place area (None = use offset)
PLACE_HOVER_Z = 0.4     # Z height for hovering over place area
PLACE_PREGRASP_Z = 0.23  # Z height for pre-place alignment (aligns XY before final descent)
PLACE_RELEASE_Z = 0.192   # Z height for releasing the mug
LIFT_Z = 0.30            # Z height for lifting after grasp

# Place Area Offset (relative to pick area, in meters)
# Only used if PLACE_HOVER_X/Y are None
PLACE_OFFSET_X = 0.2     # Move 20cm in x direction
PLACE_OFFSET_Y = 0.0     # No movement in y direction

# Control Parameters
KP_XY = 0.0007           # Proportional gain for x-y control
KD_XY = 0.0001          # Derivative gain for x-y control (damping)
MAX_VEL_XY = 0.02        # Maximum velocity in x-y plane (m/s)
APPROACH_VEL_Z = -0.04   # Velocity for z approach (negative = down)
PICK_ALIGNMENT_TOLERANCE = 3  # Pixel tolerance for alignment check
PLACE_ALIGNMENT_TOLERANCE = 5  # Pixel tolerance for alignment check
Z_TOLERANCE = 0.004       # Z position tolerance (meters)
CONTROL_FREQUENCY = 10   # Control loop frequency (Hz)
CENTROID_FILTER_ALPHA = 0.5  # EMA filter coefficient for centroid smoothing (0=no filter, 1=no smoothing)

# Gripper Parameters
GRIPPER_OPEN = 0.08      # Gripper open position
GRIPPER_CLOSE = 0.0      # Gripper close position

# Detection Parameters (HSV ranges for blob detection)
# Adjust these if default presets don't work well
# MUG_HSV_PARAMS = None      # None = use preset for 'red_mug'
# COASTER_HSV_PARAMS = None  # None = use preset for 'green_coaster'

# Target Position Parameters (percentage of image, 50 = center)
# These define where in the camera view the object should be aligned to
MUG_TARGET_X_PCT = 55      # Target X position as percentage of image width
MUG_TARGET_Y_PCT = 45      # Target Y position as percentage of image height
COASTER_TARGET_X_PCT = 49  # Target X position for coaster alignment
COASTER_TARGET_Y_PCT = 65  # Target Y position for coaster alignment

# Or specify custom HSV parameters:
MUG_HSV_PARAMS = {
    'hsv_lower': [85, 15, 0],
    'hsv_upper': [112, 65, 106],
    'min_area': 1000,
    'max_area': 50000
}

COASTER_HSV_PARAMS = {
    'hsv_lower': [65, 47, 96],
    'hsv_upper': [85, 255, 219],
    'min_area': 1000,
    'max_area': 50000
}

# Visualization
SHOW_VIS = True          # Show visualization windows during execution

# Safety Boundaries (in meters, relative to robot base frame)
# These limits prevent the robot from moving outside the safe workspace
SAFETY_BOUNDARY_X_MIN = 0.25    # Minimum X position (forward/backward)
SAFETY_BOUNDARY_X_MAX = 0.65    # Maximum X position
SAFETY_BOUNDARY_Y_MIN = -0.3   # Minimum Y position (left/right)
SAFETY_BOUNDARY_Y_MAX = 0.3    # Maximum Y position
SAFETY_BOUNDARY_Z_MIN = 0.15   # Minimum Z position (height above table)
SAFETY_BOUNDARY_Z_MAX = 0.4    # Maximum Z position
ENABLE_SAFETY_BOUNDARY = True  # Set to False to disable safety checks

# ============================================================================
# End of Configuration
# ============================================================================


class VisualServoingDemo:
    """Visual servoing demo for pick and place."""
    
    def __init__(self,
                 robot_ip: str = '192.168.1.112',
                 robot_port: int = 4242,
                 camera_serial: str = None,
                 # Task parameters
                 init_pose: np.ndarray = None,
                 home_pose: np.ndarray = None,
                 pick_hover_x: float = None,
                 pick_hover_y: float = None,
                 pick_hover_z: float = 0.20,
                 pick_pregrasp_z: float = 0.15,
                 pick_grasp_z: float = 0.05,
                 place_hover_x: float = None,
                 place_hover_y: float = None,
                 place_hover_z: float = 0.25,
                 place_pregrasp_z: float = 0.15,
                 place_release_z: float = 0.08,
                 lift_z: float = 0.30,
                 place_offset_x: float = 0.2,
                 place_offset_y: float = 0.0,
                 # Control parameters
                 Kp_xy: float = 0.0002,
                 Kd_xy: float = 0.0001,
                 max_vel_xy: float = 0.03,
                 approach_vel_z: float = -0.01,
                 pick_alignment_tolerance: int = 30,
                 place_alignment_tolerance: int = 30,
                 z_tolerance: float = 0.01,
                 centroid_filter_alpha: float = 0.3,
                 # Detection parameters
                 mug_hsv_params: dict = None,
                 coaster_hsv_params: dict = None,
                 mug_target_x_pct: float = 50,
                 mug_target_y_pct: float = 50,
                 coaster_target_x_pct: float = 50,
                 coaster_target_y_pct: float = 50,
                 control_frequency: int = 10,
                 # Safety parameters
                 enable_safety_boundary: bool = True,
                 safety_x_min: float = 0.2,
                 safety_x_max: float = 0.7,
                 safety_y_min: float = -0.4,
                 safety_y_max: float = 0.4,
                 safety_z_min: float = 0.05,
                 safety_z_max: float = 0.6,
                 verbose: bool = True):
        """
        Initialize visual servoing demo.
        
        Args:
            robot_ip: IP address of robot controller
            robot_port: Port of robot controller
            camera_serial: Serial number of wrist camera (None = auto-detect)
            init_pose: Initial joint positions [7,] or None to skip
            home_pose: Home joint positions [7,] for safe resting position
            pick_hover_x: X position for pick hover (None = use current)
            pick_hover_y: Y position for pick hover (None = use current)
            pick_hover_z: Z height for hovering over pick area
            pick_pregrasp_z: Z height for pre-grasp alignment
            pick_grasp_z: Z height for grasping
            place_hover_x: X position for place hover (None = use offset from pick)
            place_hover_y: Y position for place hover (None = use offset from pick)
            place_hover_z: Z height for hovering over place area
            place_pregrasp_z: Z height for pre-place alignment
            place_release_z: Z height for releasing
            lift_z: Z height for lifting after grasp
            place_offset_x: X offset for place area (used if place_hover_x is None)
            place_offset_y: Y offset for place area (used if place_hover_y is None)
            Kp_xy: Proportional gain for x-y control
            Kd_xy: Derivative gain for x-y control (damping)
            max_vel_xy: Maximum velocity in x-y plane
            approach_vel_z: Velocity for z approach (negative = down)
            pick_alignment_tolerance: Pixel tolerance for pick alignment
            place_alignment_tolerance: Pixel tolerance for place alignment
            z_tolerance: Z position tolerance in meters
            centroid_filter_alpha: EMA filter coefficient (0=no filter, 1=no smoothing)
            mug_hsv_params: HSV parameters for mug detection
            coaster_hsv_params: HSV parameters for coaster detection
            mug_target_x_pct: Target X position for mug (% of image width)
            mug_target_y_pct: Target Y position for mug (% of image height)
            coaster_target_x_pct: Target X position for coaster (% of image width)
            coaster_target_y_pct: Target Y position for coaster (% of image height)
            control_frequency: Control loop frequency in Hz
            enable_safety_boundary: Enable safety boundary checking
            safety_x_min: Minimum X position (meters)
            safety_x_max: Maximum X position (meters)
            safety_y_min: Minimum Y position (meters)
            safety_y_max: Maximum Y position (meters)
            safety_z_min: Minimum Z position (meters)
            safety_z_max: Maximum Z position (meters)
            verbose: Print debug information
        """
        self.verbose = verbose
        self.control_frequency = control_frequency
        self.dt = 1.0 / control_frequency
        
        # Store home pose for later use
        self.home_pose = home_pose
        
        # Task parameters
        self.pick_hover_x = pick_hover_x
        self.pick_hover_y = pick_hover_y
        self.pick_hover_z = pick_hover_z
        self.pick_pregrasp_z = pick_pregrasp_z
        self.pick_grasp_z = pick_grasp_z
        self.place_hover_x = place_hover_x
        self.place_hover_y = place_hover_y
        self.place_hover_z = place_hover_z
        self.place_pregrasp_z = place_pregrasp_z
        self.place_release_z = place_release_z
        self.lift_z = lift_z
        self.place_offset_x = place_offset_x
        self.place_offset_y = place_offset_y
        
        # Control parameters
        self.Kp_xy = Kp_xy
        self.Kd_xy = Kd_xy
        self.max_vel_xy = max_vel_xy
        self.approach_vel_z = approach_vel_z
        self.pick_alignment_tolerance = pick_alignment_tolerance
        self.place_alignment_tolerance = place_alignment_tolerance
        self.z_tolerance = z_tolerance
        self.centroid_filter_alpha = centroid_filter_alpha
        
        # Target positions
        self.mug_target_x_pct = mug_target_x_pct
        self.mug_target_y_pct = mug_target_y_pct
        self.coaster_target_x_pct = coaster_target_x_pct
        self.coaster_target_y_pct = coaster_target_y_pct
        
        # Safety boundaries
        self.enable_safety_boundary = enable_safety_boundary
        self.safety_x_min = safety_x_min
        self.safety_x_max = safety_x_max
        self.safety_y_min = safety_y_min
        self.safety_y_max = safety_y_max
        self.safety_z_min = safety_z_min
        self.safety_z_max = safety_z_max
        
        if self.enable_safety_boundary:
            self._log("Safety boundary enabled:")
            self._log(f"  X: [{self.safety_x_min:.3f}, {self.safety_x_max:.3f}] m")
            self._log(f"  Y: [{self.safety_y_min:.3f}, {self.safety_y_max:.3f}] m")
            self._log(f"  Z: [{self.safety_z_min:.3f}, {self.safety_z_max:.3f}] m")
        
        # Initialize shared memory manager
        self.shm_manager = SharedMemoryManager()
        self.shm_manager.start()
        
        # Initialize robot controller
        self._log("Initializing robot controller...")
        init_joints = None
        if init_pose is not None:
            init_joints = np.array(init_pose)
        
        self.robot = FrankaInterpolationController(
            shm_manager=self.shm_manager,
            robot_ip=robot_ip,
            robot_port=robot_port,
            frequency=200,
            Kx_scale=1.0,
            Kxd_scale=np.array([2.0, 1.5, 2.0, 1.0, 1.0, 1.0]),
            joints_init=init_joints,
            joints_init_duration=3.0,
            ctrl_mode='eef',
            verbose=False
        )
        
        # Initialize camera
        self._log("Initializing wrist camera...")
        if camera_serial is None:
            serials = SingleRealsense.get_connected_devices_serial()
            if len(serials) == 0:
                raise RuntimeError("No RealSense cameras found!")
            camera_serial = serials[0]
            self._log(f"Auto-detected camera: {camera_serial}")
        
        # Use MultiRealsense with a single camera for better reliability
        self.camera_multi = MultiRealsense(
            serial_numbers=[camera_serial],
            shm_manager=self.shm_manager,
            resolution=(640, 480),
            capture_fps=30,
            verbose=False
        )
        # Store the serial for easy access
        self.camera_serial = camera_serial
        
        # Initialize HSV detectors
        if mug_hsv_params is None:
            mug_hsv_params = PRESET_HSV_RANGES['red_mug']
        if coaster_hsv_params is None:
            coaster_hsv_params = PRESET_HSV_RANGES['green_coaster']
        
        self.mug_detector = HSVBlobDetector(**mug_hsv_params)
        self.coaster_detector = HSVBlobDetector(**coaster_hsv_params)

        self.gripper_state = GRIPPER_OPEN
        
        self._log("Initialization complete!")
    
    def _log(self, msg: str):
        """Print log message if verbose."""
        if self.verbose:
            print(f"[VisualServoingDemo] {msg}")
    
    def check_safety_boundary(self, pose: np.ndarray) -> bool:
        """
        Check if pose is within safety boundaries.
        
        Args:
            pose: EE pose [x, y, z, ...] (at least 3 elements)
            
        Returns:
            True if within boundaries, False otherwise
        """
        if not self.enable_safety_boundary:
            return True
        
        x, y, z = pose[0], pose[1], pose[2]
        
        if x < self.safety_x_min or x > self.safety_x_max:
            self._log(f"⚠️  Safety boundary violation: X={x:.3f} outside [{self.safety_x_min:.3f}, {self.safety_x_max:.3f}]")
            return False
        if y < self.safety_y_min or y > self.safety_y_max:
            self._log(f"⚠️  Safety boundary violation: Y={y:.3f} outside [{self.safety_y_min:.3f}, {self.safety_y_max:.3f}]")
            return False
        if z < self.safety_z_min or z > self.safety_z_max:
            self._log(f"⚠️  Safety boundary violation: Z={z:.3f} outside [{self.safety_z_min:.3f}, {self.safety_z_max:.3f}]")
            return False
        
        return True
    
    def clip_to_safety_boundary(self, pose: np.ndarray) -> np.ndarray:
        """
        Clip pose to safety boundaries.
        
        Args:
            pose: EE pose [x, y, z, ...] to be clipped
            
        Returns:
            Clipped pose within safety boundaries
        """
        if not self.enable_safety_boundary:
            return pose
        
        clipped_pose = pose.copy()
        original_x, original_y, original_z = pose[0], pose[1], pose[2]
        
        clipped_pose[0] = np.clip(pose[0], self.safety_x_min, self.safety_x_max)
        clipped_pose[1] = np.clip(pose[1], self.safety_y_min, self.safety_y_max)
        clipped_pose[2] = np.clip(pose[2], self.safety_z_min, self.safety_z_max)
        
        # Log if clipping occurred
        if (clipped_pose[0] != original_x or 
            clipped_pose[1] != original_y or 
            clipped_pose[2] != original_z):
            self._log(f"⚠️  Pose clipped to safety boundary:")
            self._log(f"   Original: X={original_x:.3f}, Y={original_y:.3f}, Z={original_z:.3f}")
            self._log(f"   Clipped:  X={clipped_pose[0]:.3f}, Y={clipped_pose[1]:.3f}, Z={clipped_pose[2]:.3f}")
        
        return clipped_pose
    
    def start(self):
        """Start robot and camera."""
        self._log("Starting robot controller...")
        self.robot.start(wait=True)
        self._log("Starting camera...")
        self.camera_multi.start(wait=True)
        self._log("System ready!")
    
    def stop(self):
        """Stop robot and camera."""
        self._log("Stopping system...")
        self.robot.stop(wait=True)
        self.camera_multi.stop(wait=True)
        self.shm_manager.shutdown()
        self._log("System stopped.")
    
    def get_current_pose(self) -> np.ndarray:
        """Get current end-effector pose with gripper state."""
        state = self.robot.get_state()
        pose_quat_w_gripper = state['ActualTCPPoseWGripper']
        pose_euler = pose_quat_to_euler(pose_quat_w_gripper[:7])
        pose_euler_w_gripper = np.concatenate([pose_euler, pose_quat_w_gripper[7:8]])
        return pose_euler_w_gripper
    
    def get_camera_image(self) -> np.ndarray:
        """Get current camera image."""
        # MultiRealsense returns a dict with camera index as key
        data = self.camera_multi.get()
        # Get data from the first (and only) camera
        camera_data = data[0]
        return camera_data['color']
    
    def move_to_pose(self, target_pose: np.ndarray, duration: float = 2.0, fixed_orientation: bool = True):
        """
        Move to target pose with safety boundary checking.
        
        Args:
            target_pose: Target EE pose [x, y, z, qx, qy, qz, qw] or with gripper
            duration: Time to reach target
        """
        # Apply safety boundary clipping
        safe_pose = self.clip_to_safety_boundary(target_pose)
        safe_pose[-1] = self.gripper_state  # Maintain current gripper state
        
        if fixed_orientation:
            # Keep up-right orientation to prevent drifting
            safe_pose[3:6] = [3.14, 0, -0.75]

        target_time = time.time() + duration
        self.robot.schedule_ee_waypoint(safe_pose, target_time)
        time.sleep(duration + 0.5)  # Wait for motion to complete
    
    def set_gripper(self, state: float, duration: float = 1.0):
        """
        Set gripper state.
        
        Args:
            state: 0.0 = open, 1.0 = closed
            duration: Time for gripper action
        """
        target_time = time.time() + duration
        self.gripper_state = state
        self.robot.schedule_gripper_only(np.array([state]), target_time)
        time.sleep(duration + 0.5)
    
    def go_to_home(self, duration: float = 3.0):
        """
        Move robot to home pose (joint space).
        
        Args:
            duration: Time to reach home pose
        """
        if self.home_pose is None:
            self._log("No home pose configured, skipping...")
            return
        
        self._log("Moving to home pose...")
        target_time = time.time() + duration
        self.robot.schedule_ee_waypoint(self.home_pose, target_time)
        time.sleep(duration + 0.5)
        self._log("Reached home pose.")
    
    def visual_servo_to_target(self,
                               detector: HSVBlobDetector,
                               target_z: float,
                               target_x_pct: float = 50,
                               target_y_pct: float = 50,
                               max_iterations: int = 300,
                               show_vis: bool = True,
                               fixed_orientation: bool = True,
                               alignment_tolerance: int = 30,
                               ) -> bool:
        """
        Visual servo to align detected object with target position and reach target z.
        
        Args:
            detector: HSV blob detector to use
            target_z: Target z height
            target_x_pct: Target X position as percentage of image width
            target_y_pct: Target Y position as percentage of image height
            max_iterations: Maximum control iterations
            show_vis: Show visualization window
            
        Returns:
            True if successfully aligned, False if failed
        """
        self._log(f"Starting visual servoing to z={target_z:.3f}m...")
        
        if show_vis:
            cv2.namedWindow("Visual Servoing", cv2.WINDOW_NORMAL)
        
        # Initialize error tracking for derivative term
        previous_error = None
        
        # Initialize centroid filter (EMA - Exponential Moving Average)
        filtered_centroid = None
        
        for i in range(max_iterations):
            # Get current state
            current_pose = self.get_current_pose()
            image = self.get_camera_image()
            
            # Detect object
            raw_centroid, contour, mask = detector.detect(image)
            
            if raw_centroid is None:
                self._log(f"Iteration {i}: Object not detected!")
                if show_vis:
                    cv2.imshow("Visual Servoing", image)
                    cv2.waitKey(1)
                time.sleep(self.dt)
                continue
            
            # Apply EMA filter to centroid position
            if filtered_centroid is None:
                # First detection, initialize filter
                filtered_centroid = raw_centroid
            else:
                # Apply exponential moving average filter
                # filtered = alpha * new + (1 - alpha) * old
                filtered_centroid = (
                    int(self.centroid_filter_alpha * raw_centroid[0] + 
                        (1 - self.centroid_filter_alpha) * filtered_centroid[0]),
                    int(self.centroid_filter_alpha * raw_centroid[1] + 
                        (1 - self.centroid_filter_alpha) * filtered_centroid[1])
                )
            
            # Use filtered centroid for control
            centroid = filtered_centroid
            
            # Calculate target position from percentage
            h, w = image.shape[:2]
            target_pos = (int(w * target_x_pct / 100.0), int(h * target_y_pct / 100.0))
            
            # Check if aligned
            xy_aligned = is_aligned(centroid, target_pos, alignment_tolerance)
            z_aligned = abs(current_pose[2] - target_z) < self.z_tolerance
            
            if xy_aligned and z_aligned:
                self._log(f"Iteration {i}: Alignment successful!")
                if show_vis:
                    vis_image = detector.visualize(image, centroid, contour)
                    # Draw target position
                    cv2.circle(vis_image, target_pos, 5, (0, 255, 255), -1)
                    cv2.circle(vis_image, target_pos, 25, (0, 255, 255), 2)
                    cv2.putText(vis_image, "ALIGNED", (10, 60),
                              cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                    cv2.imshow("Visual Servoing", vis_image)
                    cv2.waitKey(1000)
                    cv2.destroyWindow("Visual Servoing")
                return True
            
            # Compute control command with PD control
            target_pose, current_error = compute_control_command(
                centroid, target_pos, current_pose,
                Kp_xy=self.Kp_xy, 
                Kd_xy=self.Kd_xy,
                max_vel_xy=self.max_vel_xy,
                previous_error=previous_error,
                dt=self.dt
            )
            
            # Update previous error for next iteration
            previous_error = current_error
            
            # Adjust z with constant velocity
            if not z_aligned:
                if current_pose[2] > target_z:
                    target_pose[2] = current_pose[2] + self.approach_vel_z * self.dt
                else:
                    target_pose[2] = target_z

            if fixed_orientation:
                # Keep up-right orientation to prevent drifting
                target_pose[3:6] = [3.14, 0, -0.75]
            
            # Apply safety boundary clipping
            safe_pose = self.clip_to_safety_boundary(target_pose)
            safe_pose[-1] = self.gripper_state  # Maintain current gripper state
            
            # Send command
            target_time = time.time() + self.dt
            self.robot.schedule_ee_waypoint(safe_pose, target_time)
            
            # Visualize
            if show_vis:
                vis_image = detector.visualize(image, centroid, contour)
                
                # Draw raw centroid in red (for debugging)
                cv2.circle(vis_image, raw_centroid, 3, (0, 0, 255), -1)
                cv2.putText(vis_image, "Raw", (raw_centroid[0] + 5, raw_centroid[1] - 5),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
                
                # Draw filtered centroid in green (used for control)
                cv2.circle(vis_image, centroid, 5, (0, 255, 0), -1)
                cv2.putText(vis_image, "Filtered", (centroid[0] + 5, centroid[1] + 5),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
                
                status = f"Iter: {i} | XY: {'OK' if xy_aligned else 'NO'} | Z: {'OK' if z_aligned else 'NO'}"
                cv2.putText(vis_image, status, (10, 60),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.imshow("Visual Servoing", vis_image)
                cv2.waitKey(1)
            
            time.sleep(self.dt)
        
        self._log(f"Visual servoing failed after {max_iterations} iterations!")
        if show_vis:
            cv2.destroyWindow("Visual Servoing")
        return False
    
    def run_pick_and_place(self, show_vis: bool = True, 
                          place_offset_x: float = 0.2, 
                          place_offset_y: float = 0.0) -> bool:
        """
        Run complete pick and place sequence.
        
        Args:
            show_vis: Show visualization windows
            place_offset_x: X offset for place area relative to pick area (meters)
            place_offset_y: Y offset for place area relative to pick area (meters)
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Step 0: Open gripper
            self._log("=" * 60)
            self._log("Step 0: Opening gripper...")
            self._log("=" * 60)
            self.set_gripper(GRIPPER_OPEN)
            
            # Step 1: Move to pick hover position
            self._log("=" * 60)
            self._log("Step 1: Moving to pick hover position...")
            self._log("=" * 60)
            current_pose = self.get_current_pose()
            hover_pose = current_pose.copy()
            if self.pick_hover_x is not None:
                hover_pose[0] = self.pick_hover_x
            if self.pick_hover_y is not None:
                hover_pose[1] = self.pick_hover_y
            hover_pose[2] = self.pick_hover_z
            self.move_to_pose(hover_pose, duration=2.0)
            
            # Step 2: Visual servo to pre-grasp position (align XY)
            self._log("=" * 60)
            self._log("Step 2: Visual servoing to pre-grasp position (aligning XY)...")
            self._log("=" * 60)
            success = self.visual_servo_to_target(
                self.mug_detector,
                self.pick_pregrasp_z,
                target_x_pct=self.mug_target_x_pct,
                target_y_pct=self.mug_target_y_pct,
                max_iterations=500,
                show_vis=show_vis,
                alignment_tolerance=self.pick_alignment_tolerance,
            )
            if not success:
                self._log("Failed to align with mug at pre-grasp!")
                return False
            
            # Step 3: Descend straight down to grasp position
            self._log("=" * 60)
            self._log("Step 3: Descending to grasp position...")
            self._log("=" * 60)
            current_pose = self.get_current_pose()
            grasp_pose = current_pose.copy()
            grasp_pose[2] = self.pick_grasp_z
            self.move_to_pose(grasp_pose, duration=1.5)
            
            self._log("Grasping mug...")
            self.set_gripper(GRIPPER_CLOSE, duration=1.5)
            
            # Step 4: Lift and move to place hover position
            self._log("=" * 60)
            self._log("Step 4: Lifting mug and moving to place area...")
            self._log("=" * 60)
            current_pose = self.get_current_pose()
            lift_pose = current_pose.copy()
            lift_pose[2] = self.lift_z
            self.move_to_pose(lift_pose, duration=2.0)
            
            # Move to place hover area
            place_hover_pose = current_pose.copy()
            if self.place_hover_x is not None:
                place_hover_pose[0] = self.place_hover_x
            elif place_offset_x is not None:
                place_hover_pose[0] += place_offset_x
            
            if self.place_hover_y is not None:
                place_hover_pose[1] = self.place_hover_y
            elif place_offset_y is not None:
                place_hover_pose[1] += place_offset_y
            
            place_hover_pose[2] = self.place_hover_z
            self.move_to_pose(place_hover_pose, duration=3.0)
            
            # Step 5: Visual servo to pre-place position (align XY above coaster)
            self._log("=" * 60)
            self._log("Step 5: Visual servoing to pre-place position (aligning XY)...")
            self._log("=" * 60)
            success = self.visual_servo_to_target(
                self.coaster_detector,
                self.place_pregrasp_z,
                target_x_pct=self.coaster_target_x_pct,
                target_y_pct=self.coaster_target_y_pct,
                max_iterations=500,
                show_vis=show_vis,
                alignment_tolerance=self.place_alignment_tolerance,
            )
            if not success:
                self._log("Failed to align with coaster at pre-place!")
                return False
            
            # Step 6: Descend straight down to release position
            self._log("=" * 60)
            self._log("Step 6: Descending to release position...")
            self._log("=" * 60)
            current_pose = self.get_current_pose()
            release_pose = current_pose.copy()
            release_pose[2] = self.place_release_z
            self.move_to_pose(release_pose, duration=1.5)
            
            self._log("Releasing mug...")
            self.set_gripper(GRIPPER_OPEN, duration=1.5)
            
            # Step 7: Return to home
            self._log("=" * 60)
            self._log("Step 7: Returning to home position...")
            self._log("=" * 60)
            current_pose = self.get_current_pose()
            home_pose = current_pose.copy()
            home_pose[2] = self.lift_z
            self.move_to_pose(home_pose, duration=2.0)
            
            self._log("=" * 60)
            self._log("Pick and place completed successfully!")
            self._log("=" * 60)
            return True
            
        except Exception as e:
            self._log(f"Error during pick and place: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def tune_hsv_params(self, object_name: str = "object", tune_target: bool = False):
        """
        Interactive HSV parameter tuning.
        
        Args:
            object_name: Name of object being tuned (for display)
            tune_target: Whether to also tune target position
        """
        self._log(f"Starting HSV parameter tuning for {object_name}...")
        
        # Get initial parameters based on object name
        initial_params = None
        if object_name.lower() == "mug":
            # Get current mug detector parameters
            initial_params = {
                'hsv_lower': self.mug_detector.hsv_lower.tolist(),
                'hsv_upper': self.mug_detector.hsv_upper.tolist(),
                'min_area': self.mug_detector.min_area,
                'max_area': self.mug_detector.max_area,
                'target_x_pct': int(self.mug_target_x_pct),
                'target_y_pct': int(self.mug_target_y_pct)
            }
        elif object_name.lower() == "coaster":
            # Get current coaster detector parameters
            initial_params = {
                'hsv_lower': self.coaster_detector.hsv_lower.tolist(),
                'hsv_upper': self.coaster_detector.hsv_upper.tolist(),
                'min_area': self.coaster_detector.min_area,
                'max_area': self.coaster_detector.max_area,
                'target_x_pct': int(self.coaster_target_x_pct),
                'target_y_pct': int(self.coaster_target_y_pct)
            }
        
        tuner = HSVTuner(
            window_name=f"HSV Tuner - {object_name}",
            tune_target=tune_target,
            initial_params=initial_params
        )
        params = tuner.run(
            camera_getter=self.get_camera_image,
            robot_pose_getter=self.get_current_pose
        )
        self._log("Tuning complete!")
        self._log("Parameters:")
        for key, value in params.items():
            self._log(f"  {key}: {value}")
        return params
    
    def __enter__(self):
        self.start()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()


def main():
    parser = argparse.ArgumentParser(description="Visual servoing pick and place demo")
    parser.add_argument('--tune_mug', action='store_true',
                       help='Tune HSV parameters for mug detection')
    parser.add_argument('--tune_coaster', action='store_true',
                       help='Tune HSV parameters for coaster detection')
    parser.add_argument('--tune_target', action='store_true',
                       help='Also tune target position (use with --tune_mug or --tune_coaster)')
    
    args = parser.parse_args()
    
    # Initialize demo with MACRO parameters
    demo = VisualServoingDemo(
        robot_ip=ROBOT_IP,
        robot_port=ROBOT_PORT,
        camera_serial=CAMERA_SERIAL,
        init_pose=INIT_JOINTS,
        home_pose=HOME_POSE,
        pick_hover_x=PICK_HOVER_X,
        pick_hover_y=PICK_HOVER_Y,
        pick_hover_z=PICK_HOVER_Z,
        pick_pregrasp_z=PICK_PREGRASP_Z,
        pick_grasp_z=PICK_GRASP_Z,
        place_hover_x=PLACE_HOVER_X,
        place_hover_y=PLACE_HOVER_Y,
        place_hover_z=PLACE_HOVER_Z,
        place_pregrasp_z=PLACE_PREGRASP_Z,
        place_release_z=PLACE_RELEASE_Z,
        lift_z=LIFT_Z,
        place_offset_x=PLACE_OFFSET_X,
        place_offset_y=PLACE_OFFSET_Y,
        Kp_xy=KP_XY,
        Kd_xy=KD_XY,
        max_vel_xy=MAX_VEL_XY,
        approach_vel_z=APPROACH_VEL_Z,
        pick_alignment_tolerance=PICK_ALIGNMENT_TOLERANCE,
        place_alignment_tolerance=PLACE_ALIGNMENT_TOLERANCE,
        z_tolerance=Z_TOLERANCE,
        centroid_filter_alpha=CENTROID_FILTER_ALPHA,
        mug_hsv_params=MUG_HSV_PARAMS,
        coaster_hsv_params=COASTER_HSV_PARAMS,
        mug_target_x_pct=MUG_TARGET_X_PCT,
        mug_target_y_pct=MUG_TARGET_Y_PCT,
        coaster_target_x_pct=COASTER_TARGET_X_PCT,
        coaster_target_y_pct=COASTER_TARGET_Y_PCT,
        control_frequency=CONTROL_FREQUENCY,
        enable_safety_boundary=ENABLE_SAFETY_BOUNDARY,
        safety_x_min=SAFETY_BOUNDARY_X_MIN,
        safety_x_max=SAFETY_BOUNDARY_X_MAX,
        safety_y_min=SAFETY_BOUNDARY_Y_MIN,
        safety_y_max=SAFETY_BOUNDARY_Y_MAX,
        safety_z_min=SAFETY_BOUNDARY_Z_MIN,
        safety_z_max=SAFETY_BOUNDARY_Z_MAX,
        verbose=True
    )
    
    with demo:
        # Tuning mode
        if args.tune_mug:
            print("\n" + "=" * 60)
            print("TUNING MODE: Mug Detection")
            if args.tune_target:
                print("(Including target position tuning)")
            print("=" * 60)
            demo.tune_hsv_params("mug", tune_target=args.tune_target)
            return
        
        if args.tune_coaster:
            print("\n" + "=" * 60)
            print("TUNING MODE: Coaster Detection")
            if args.tune_target:
                print("(Including target position tuning)")
            print("=" * 60)
            demo.tune_hsv_params("coaster", tune_target=args.tune_target)
            return
        
        # Move to home pose on startup
        print("\n" + "=" * 60)
        print("INITIALIZATION COMPLETE")
        print("=" * 60)
        demo.go_to_home()
        
        # Interactive control loop
        print("\n" + "=" * 60)
        print("INTERACTIVE MODE")
        print("=" * 60)
        print("Controls:")
        print("  [Enter/Space] - Start pick and place")
        print("  [h]           - Return to home pose")
        print("  [q]           - Quit")
        print("=" * 60)
        
        while True:
            user_input = input("\nWaiting for command: ").strip().lower()
            
            if user_input == 'q':
                print("Exiting...")
                break
            
            elif user_input == 'h':
                demo.go_to_home()
            
            elif user_input == '' or user_input == ' ':
                # Start pick and place
                print("\n" + "=" * 60)
                print("STARTING PICK AND PLACE DEMO")
                print("=" * 60)
                
                success = demo.run_pick_and_place(
                    show_vis=SHOW_VIS,
                    place_offset_x=PLACE_OFFSET_X,
                    place_offset_y=PLACE_OFFSET_Y
                )
                
                if success:
                    print("\n" + "=" * 60)
                    print("✓ Demo completed successfully!")
                    print("=" * 60)
                else:
                    print("\n" + "=" * 60)
                    print("✗ Demo failed!")
                    print("=" * 60)
                
                # Return to home after completion
                demo.go_to_home()
            
            else:
                print(f"Unknown command: '{user_input}'")
                print("Use [Enter/Space] to start, [h] for home, or [q] to quit")


if __name__ == '__main__':
    main()
