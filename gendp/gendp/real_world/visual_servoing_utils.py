"""
Visual servoing utilities for pick and place demo.
Includes HSV blob detection and parameter tuning GUI.
"""

import cv2
import numpy as np
from typing import Tuple, Optional, Dict
from scipy.spatial.transform import Rotation as R


class HSVBlobDetector:
    """HSV-based blob detector for object detection."""
    
    def __init__(self, 
                 hsv_lower: np.ndarray,
                 hsv_upper: np.ndarray,
                 min_area: int = 500,
                 max_area: int = 50000):
        """
        Initialize HSV blob detector.
        
        Args:
            hsv_lower: Lower HSV threshold (H, S, V)
            hsv_upper: Upper HSV threshold (H, S, V)
            min_area: Minimum blob area in pixels
            max_area: Maximum blob area in pixels
        """
        self.hsv_lower = np.array(hsv_lower)
        self.hsv_upper = np.array(hsv_upper)
        self.min_area = min_area
        self.max_area = max_area
    
    def detect(self, image: np.ndarray) -> Tuple[Optional[Tuple[int, int]], Optional[np.ndarray], np.ndarray]:
        """
        Detect blob in image.
        
        Args:
            image: BGR image from camera
            
        Returns:
            centroid: (x, y) pixel coordinates of blob center, or None if not found
            contour: Largest contour, or None if not found
            mask: Binary mask of detection
        """
        # Convert to HSV
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        
        # Create mask
        mask = cv2.inRange(hsv, self.hsv_lower, self.hsv_upper)
        
        # Apply morphological operations to clean up mask
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        
        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return None, None, mask
        
        # Find largest contour within area range
        valid_contours = [c for c in contours 
                         if self.min_area <= cv2.contourArea(c) <= self.max_area]
        
        if not valid_contours:
            return None, None, mask
        
        largest_contour = max(valid_contours, key=cv2.contourArea)
        
        # Compute centroid
        M = cv2.moments(largest_contour)
        if M["m00"] == 0:
            return None, None, mask
        
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
        
        return (cx, cy), largest_contour, mask
    
    def visualize(self, image: np.ndarray, centroid: Optional[Tuple[int, int]], 
                  contour: Optional[np.ndarray], show_mask: bool = True) -> np.ndarray:
        """
        Visualize detection results.
        
        Args:
            image: Original BGR image
            centroid: Detected centroid
            contour: Detected contour
            show_mask: Whether to show mask overlay
            
        Returns:
            Annotated image
        """
        vis_image = image.copy()
        
        # Draw contour
        if contour is not None:
            cv2.drawContours(vis_image, [contour], -1, (0, 255, 0), 2)
        
        # Draw centroid
        if centroid is not None:
            cv2.circle(vis_image, centroid, 10, (0, 0, 255), -1)
            cv2.circle(vis_image, centroid, 15, (255, 255, 255), 2)
            # Draw crosshair
            cv2.line(vis_image, (centroid[0] - 20, centroid[1]), 
                    (centroid[0] + 20, centroid[1]), (255, 255, 255), 2)
            cv2.line(vis_image, (centroid[0], centroid[1] - 20), 
                    (centroid[0], centroid[1] + 20), (255, 255, 255), 2)
        
        # Draw center of image
        h, w = image.shape[:2]
        cv2.circle(vis_image, (w//2, h//2), 5, (255, 0, 255), -1)
        cv2.circle(vis_image, (w//2, h//2), 30, (255, 0, 255), 2)
        
        return vis_image


class HSVTuner:
    """Interactive HSV parameter tuner with OpenCV GUI."""
    
    def __init__(self, window_name: str = "HSV Tuner", tune_target: bool = False,
                 initial_params: dict = None):
        """
        Initialize HSV tuner.
        
        Args:
            window_name: Name of OpenCV window
            tune_target: Whether to also tune target position
            initial_params: Initial HSV parameters to start with (dict with keys:
                          hsv_lower, hsv_upper, min_area, max_area, target_x_pct, target_y_pct)
        """
        self.window_name = window_name
        self.tune_target = tune_target
        
        # Set default values
        self.h_lower = 0
        self.h_upper = 180
        self.s_lower = 0
        self.s_upper = 255
        self.v_lower = 0
        self.v_upper = 255
        self.min_area = 500
        self.max_area = 50000
        # Target position as percentage of image (50 = center)
        self.target_x_pct = 50
        self.target_y_pct = 50
        
        # Override with initial parameters if provided
        if initial_params is not None:
            if 'hsv_lower' in initial_params:
                self.h_lower = initial_params['hsv_lower'][0]
                self.s_lower = initial_params['hsv_lower'][1]
                self.v_lower = initial_params['hsv_lower'][2]
            if 'hsv_upper' in initial_params:
                self.h_upper = initial_params['hsv_upper'][0]
                self.s_upper = initial_params['hsv_upper'][1]
                self.v_upper = initial_params['hsv_upper'][2]
            if 'min_area' in initial_params:
                self.min_area = initial_params['min_area']
            if 'max_area' in initial_params:
                self.max_area = initial_params['max_area']
            if 'target_x_pct' in initial_params:
                self.target_x_pct = initial_params['target_x_pct']
            if 'target_y_pct' in initial_params:
                self.target_y_pct = initial_params['target_y_pct']
        
    def _nothing(self, x):
        """Dummy callback for trackbars."""
        pass
    
    def create_window(self):
        """Create OpenCV window with trackbars."""
        cv2.namedWindow(self.window_name)
        
        # HSV trackbars
        cv2.createTrackbar("H Lower", self.window_name, self.h_lower, 180, self._nothing)
        cv2.createTrackbar("H Upper", self.window_name, self.h_upper, 180, self._nothing)
        cv2.createTrackbar("S Lower", self.window_name, self.s_lower, 255, self._nothing)
        cv2.createTrackbar("S Upper", self.window_name, self.s_upper, 255, self._nothing)
        cv2.createTrackbar("V Lower", self.window_name, self.v_lower, 255, self._nothing)
        cv2.createTrackbar("V Upper", self.window_name, self.v_upper, 255, self._nothing)
        
        # Area trackbars
        cv2.createTrackbar("Min Area", self.window_name, self.min_area, 10000, self._nothing)
        cv2.createTrackbar("Max Area", self.window_name, self.max_area // 10, 10000, self._nothing)
        
        # Target position trackbars (if enabled)
        if self.tune_target:
            cv2.createTrackbar("Target X %", self.window_name, self.target_x_pct, 100, self._nothing)
            cv2.createTrackbar("Target Y %", self.window_name, self.target_y_pct, 100, self._nothing)
    
    def get_params(self) -> Dict:
        """
        Get current parameters from trackbars.
        
        Returns:
            Dictionary with HSV bounds, area thresholds, and optionally target position
        """
        self.h_lower = cv2.getTrackbarPos("H Lower", self.window_name)
        self.h_upper = cv2.getTrackbarPos("H Upper", self.window_name)
        self.s_lower = cv2.getTrackbarPos("S Lower", self.window_name)
        self.s_upper = cv2.getTrackbarPos("S Upper", self.window_name)
        self.v_lower = cv2.getTrackbarPos("V Lower", self.window_name)
        self.v_upper = cv2.getTrackbarPos("V Upper", self.window_name)
        self.min_area = cv2.getTrackbarPos("Min Area", self.window_name)
        self.max_area = cv2.getTrackbarPos("Max Area", self.window_name) * 10
        
        params = {
            'hsv_lower': [self.h_lower, self.s_lower, self.v_lower],
            'hsv_upper': [self.h_upper, self.s_upper, self.v_upper],
            'min_area': self.min_area,
            'max_area': self.max_area
        }
        
        if self.tune_target:
            self.target_x_pct = cv2.getTrackbarPos("Target X %", self.window_name)
            self.target_y_pct = cv2.getTrackbarPos("Target Y %", self.window_name)
            params['target_x_pct'] = self.target_x_pct
            params['target_y_pct'] = self.target_y_pct
        
        return params
    
    def run(self, camera_getter, robot_pose_getter=None):
        """
        Run interactive tuning loop.
        
        Args:
            camera_getter: Callable that returns BGR image from camera
            robot_pose_getter: Optional callable that returns robot EE pose [x, y, z, ...]
        """
        self.create_window()
        
        print("=" * 60)
        print("HSV Parameter Tuner")
        print("=" * 60)
        print("Adjust the trackbars to tune HSV detection parameters")
        if self.tune_target:
            print("Target position can be adjusted with Target X % and Target Y % trackbars")
        print("Press 'q' to quit")
        print("Press 's' to save current parameters")
        print("=" * 60)
        
        detector = HSVBlobDetector([0, 0, 0], [180, 255, 255])
        
        while True:
            # Get current frame
            image = camera_getter()
            if image is None:
                print("Warning: Failed to get image from camera")
                continue
            
            # Get current parameters
            params = self.get_params()
            
            # Update detector
            detector.hsv_lower = np.array(params['hsv_lower'])
            detector.hsv_upper = np.array(params['hsv_upper'])
            detector.min_area = params['min_area']
            detector.max_area = params['max_area']
            
            # Detect blob
            centroid, contour, mask = detector.detect(image)
            
            # Visualize
            vis_image = detector.visualize(image, centroid, contour)
            
            # Draw target position if tuning
            h, w = image.shape[:2]
            if self.tune_target:
                target_x = int(w * params['target_x_pct'] / 100.0)
                target_y = int(h * params['target_y_pct'] / 100.0)
                # Draw target as a different color crosshair
                cv2.circle(vis_image, (target_x, target_y), 5, (0, 255, 255), -1)
                cv2.circle(vis_image, (target_x, target_y), 25, (0, 255, 255), 2)
                cv2.line(vis_image, (target_x - 30, target_y), 
                        (target_x + 30, target_y), (0, 255, 255), 2)
                cv2.line(vis_image, (target_x, target_y - 30), 
                        (target_x, target_y + 30), (0, 255, 255), 2)
            
            # Create side-by-side display
            mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
            display = np.hstack([vis_image, mask_bgr])
            
            # Add text overlays
            y_offset = 30
            area = cv2.contourArea(contour) if contour is not None else 0
            text = f"Centroid: {centroid} | Area: {area:.0f}"
            cv2.putText(display, text, (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.7, (255, 255, 255), 2)
            y_offset += 30
            
            # Display target position if tuning
            if self.tune_target:
                target_x = int(w * params['target_x_pct'] / 100.0)
                target_y = int(h * params['target_y_pct'] / 100.0)
                text = f"Target: ({target_x}, {target_y})"
                cv2.putText(display, text, (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 
                           0.7, (0, 255, 255), 2)
                y_offset += 30
            
            # Display robot pose if available
            if robot_pose_getter is not None:
                try:
                    pose = robot_pose_getter()
                    if pose is not None:
                        # Display position and gripper state
                        if len(pose) >= 3:
                            text = f"Robot XYZ: ({pose[0]:.3f}, {pose[1]:.3f}, {pose[2]:.3f})"
                            cv2.putText(display, text, (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 
                                       0.6, (0, 255, 0), 2)
                            y_offset += 25
                        if len(pose) >= 7:
                            text = f"Robot Quat: ({pose[3]:.2f}, {pose[4]:.2f}, {pose[5]:.2f}, {pose[6]:.2f})"
                            cv2.putText(display, text, (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 
                                       0.6, (0, 255, 0), 2)
                            y_offset += 25
                        if len(pose) >= 8:
                            gripper_state = pose[7]
                            text = f"Gripper: {gripper_state:.3f}"
                            cv2.putText(display, text, (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 
                                       0.6, (0, 255, 0), 2)
                except Exception as e:
                    pass  # Silently ignore errors in getting robot pose
            
            # Show
            cv2.imshow(self.window_name, display)
            
            # Handle keys
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                print("\nCurrent parameters:")
                print(f"  hsv_lower = {params['hsv_lower']}")
                print(f"  hsv_upper = {params['hsv_upper']}")
                print(f"  min_area = {params['min_area']}")
                print(f"  max_area = {params['max_area']}")
                if self.tune_target:
                    print(f"  target_x_pct = {params['target_x_pct']}")
                    print(f"  target_y_pct = {params['target_y_pct']}")
                print()
        
        cv2.destroyWindow(self.window_name)
        return params


def compute_pixel_error(centroid: Tuple[int, int], 
                        target: Tuple[int, int]) -> Tuple[float, float]:
    """
    Compute pixel error between detected centroid and target.
    
    Args:
        centroid: Detected centroid (x, y)
        target: Target pixel location (x, y)
        
    Returns:
        (dx, dy): Pixel errors in x and y
    """
    dx = target[0] - centroid[0]
    dy = target[1] - centroid[1]
    return dx, dy


def compute_control_command(centroid: Tuple[int, int],
                           target: Tuple[int, int],
                           current_pose: np.ndarray,
                           Kp_xy: float = 0.0002,
                           Kd_xy: float = 0.0,
                           max_vel_xy: float = 0.05,
                           previous_error: Optional[Tuple[float, float]] = None,
                           dt: float = 0.1) -> Tuple[np.ndarray, Tuple[float, float]]:
    """
    Compute control command for visual servoing with PD control.
    
    Args:
        centroid: Detected centroid (x, y)
        target: Target pixel location (x, y)
        current_pose: Current EE pose [x, y, z, rx, ry, rz] or [..., gripper]
        Kp_xy: Proportional gain for x-y control
        Kd_xy: Derivative gain for x-y control (damping)
        max_vel_xy: Maximum velocity in x-y plane (m/s)
        previous_error: Previous pixel error (dx, dy) for derivative term
        dt: Time step for derivative calculation
        
    Returns:
        Tuple of (target_pose, current_error) where current_error is (dx, dy)
    """
    # Compute pixel error
    dx, dy = compute_pixel_error(centroid, target)
    current_error = (dx, dy)
    
    # Proportional term
    # Note: Camera x maps to robot -y, camera y maps to robot -x (typical wrist cam mounting)
    vel_x_p = -Kp_xy * dy
    vel_y_p = -Kp_xy * dx
    
    # Derivative term (damping)
    vel_x_d = 0.0
    vel_y_d = 0.0
    if previous_error is not None and Kd_xy > 0:
        prev_dx, prev_dy = previous_error
        error_rate_x = (dx - prev_dx) / dt
        error_rate_y = (dy - prev_dy) / dt
        vel_x_d = -Kd_xy * error_rate_y
        vel_y_d = -Kd_xy * error_rate_x
    
    # Total velocity (PD control)
    vel_x = vel_x_p + vel_x_d
    vel_y = vel_y_p + vel_y_d
    
    # Clip velocity
    vel_x = np.clip(vel_x, -max_vel_xy, max_vel_xy)
    vel_y = np.clip(vel_y, -max_vel_xy, max_vel_xy)
    
    # Create target pose
    target_pose = current_pose.copy()
    target_pose[0] += vel_x
    target_pose[1] += vel_y
    
    return target_pose, current_error


def is_aligned(centroid: Tuple[int, int], 
               target: Tuple[int, int],
               tolerance: int = 20) -> bool:
    """
    Check if centroid is aligned with target within tolerance.
    
    Args:
        centroid: Detected centroid (x, y)
        target: Target pixel location (x, y)
        tolerance: Tolerance in pixels
        
    Returns:
        True if aligned, False otherwise
    """
    dx, dy = compute_pixel_error(centroid, target)
    distance = np.sqrt(dx**2 + dy**2)
    return distance < tolerance


def is_mug_grasped(centroid: Tuple[int, int],
                   image_center: Tuple[int, int],
                   current_z: float,
                   target_z: float,
                   pixel_tolerance: int = 30,
                   z_tolerance: float = 0.01) -> bool:
    """
    Check if mug is ready to be grasped.
    
    Args:
        centroid: Detected mug centroid
        image_center: Center of image
        current_z: Current gripper z position
        target_z: Target z position for grasping
        pixel_tolerance: Alignment tolerance in pixels
        z_tolerance: Z position tolerance in meters
        
    Returns:
        True if ready to grasp, False otherwise
    """
    aligned = is_aligned(centroid, image_center, pixel_tolerance)
    at_height = abs(current_z - target_z) < z_tolerance
    return aligned and at_height


def is_coaster_surrounding_mug(mug_centroid: Tuple[int, int],
                                coaster_contour: np.ndarray,
                                margin: int = 10) -> bool:
    """
    Check if coaster contour surrounds mug centroid.
    
    Args:
        mug_centroid: Detected mug centroid (x, y)
        coaster_contour: Detected coaster contour
        margin: Margin in pixels (positive = coaster should be larger than just touching)
        
    Returns:
        True if coaster surrounds mug, False otherwise
    """
    if coaster_contour is None:
        return False
    
    # Check if point is inside contour
    dist = cv2.pointPolygonTest(coaster_contour, mug_centroid, True)
    
    # Positive dist means inside, we want it to be inside with some margin
    return dist > margin

def pose_quat_to_euler(pose_quat: np.ndarray) -> np.ndarray:
    """
    Convert pose from quaternion to euler angles.
    
    Args:
        pose_quat: Pose in [x, y, z, qx, qy, qz, qw] format

    Returns:
        pose_euler: Pose in [x, y, z, roll, pitch, yaw] format
    """

    pos = pose_quat[:3]
    quat = pose_quat[3:7]
    r = R.from_quat([quat[0], quat[1], quat[2], quat[3]])
    euler = r.as_euler('xyz', degrees=False)
    pose_euler = np.concatenate([pos, euler])
    
    return pose_euler


# Preset HSV ranges for common objects
PRESET_HSV_RANGES = {
    'red_mug': {
        'hsv_lower': [0, 100, 100],
        'hsv_upper': [10, 255, 255],
        'min_area': 1000,
        'max_area': 50000
    },
    'green_coaster': {
        'hsv_lower': [40, 50, 50],
        'hsv_upper': [80, 255, 255],
        'min_area': 500,
        'max_area': 30000
    },
    'blue_object': {
        'hsv_lower': [100, 100, 100],
        'hsv_upper': [130, 255, 255],
        'min_area': 500,
        'max_area': 30000
    }
}
