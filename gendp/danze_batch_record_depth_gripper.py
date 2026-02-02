import os
import time
import numpy as np
import argparse
import cv2
from multiprocessing.managers import SharedMemoryManager
from gendp.real_world.single_realsense import SingleRealsense
# 引入轻量级的 FrankaInterface
from franka_interface import FrankaInterface

def get_next_subfolder_id(folder_path):
    if not os.path.exists(folder_path):
        return 0
    existing_dirs = [d for d in os.listdir(folder_path) if d.isdigit()]
    if not existing_dirs:
        return 0
    return max(int(d) for d in existing_dirs) + 1

class ManualRecorder:
    def __init__(self, serial_number, base_path, task_name, robot_ip):
        self.serial_number = serial_number
        self.target_root = os.path.join(base_path, task_name)
        self.robot_ip = robot_ip
        os.makedirs(self.target_root, exist_ok=True)

    def start_camera_with_retry(self, shm_manager, max_retries=5, retry_delay=3.0):
        params = {
            'shm_manager': shm_manager,
            'serial_number': self.serial_number,
            'enable_color': True,
            'enable_depth': True,
            'capture_fps': 30,
            'put_fps': 30,
            'resolution': (640, 480)
        }
        for attempt in range(max_retries):
            print(f"\n[Attempt {attempt + 1}] Starting camera {self.serial_number}...")
            camera = SingleRealsense(**params)
            camera.start(wait=False)
            time.sleep(retry_delay)
            if camera.is_ready:
                print(f"✅ Camera {self.serial_number} is ready!")
                camera.start_wait()
                return camera
            else:
                print(f"⚠️ Camera failed on attempt {attempt + 1}.")
                camera.stop(wait=True)
                time.sleep(1.0)
        raise RuntimeError(f"❌ Failed to start camera {self.serial_number}.")

    def run(self):
        with SharedMemoryManager() as shm_manager:
            realsense = self.start_camera_with_retry(shm_manager)
            
            # --- 核心修改：初始化机器人接口 ---
            print(f"🤖 Connecting to Robot at {self.robot_ip}...")
            robot = FrankaInterface(ip=self.robot_ip)
            
            try:
                depth_scale = realsense.get_depth_scale()
                print("\n" + "="*30)
                print("操作指南:")
                print("  [C]: 开始录制 (Start)")
                print("  [S]: 停止录制 (Stop & Save)")
                print("  [G]: 关闭夹爪 (Close)")
                print("  [O]: 开启夹爪 (Open)")
                print("  [Q]: 退出程序 (Quit)")
                print("="*30)

                while True:
                    out = realsense.get()
                    if out is None:
                        continue

                    color_img = out['color']
                    display_img = cv2.cvtColor(color_img, cv2.COLOR_RGB2BGR)
                    cv2.putText(display_img, "G:Close | O:Open | C:Start | Q:Quit", (10, 30), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    cv2.imshow('Camera Preview', display_img)
                    
                    key = cv2.waitKey(1) & 0xFF
                    
                    # --- 夹爪快捷控制 ---
                    if key == ord('g'):
                        print("✊ Gripper Close")
                        robot.control_gripper(True)
                    elif key == ord('o'):
                        print("✋ Gripper Open")
                        robot.control_gripper(False)
                    
                    elif key == ord('c'):
                        trial_id = get_next_subfolder_id(self.target_root)
                        trial_dir = os.path.join(self.target_root, str(trial_id))
                        os.makedirs(trial_dir, exist_ok=True)
                        
                        video_path = os.path.join(trial_dir, 'video_L.mp4')
                        depth_output_path = os.path.join(trial_dir, 'depth.npy')
                        
                        all_depth_frames = []
                        realsense.start_recording(video_path)
                        print(f"🔴 Recording Trial {trial_id}... Press 'S' to Stop.")

                        while True:
                            loop_start = time.time()
                            rec_out = realsense.get() ## has both ''color'' and ''depth''
                            
                            # 在录制循环中也要监听按键
                            inner_key = cv2.waitKey(1) & 0xFF
                            if inner_key == ord('g'):
                                robot.control_gripper(True)
                                print("✊ Gripper Close (Recording)")
                            elif inner_key == ord('o'):
                                robot.control_gripper(False)
                                print("✋ Gripper Open (Recording)")
                            elif inner_key == ord('s'):
                                realsense.stop_recording()
                                if all_depth_frames:
                                    np.save(depth_output_path, np.stack(all_depth_frames, axis=0))
                                    print(f"⏹️ Stopped. Saved {len(all_depth_frames)} frames to {trial_id}")
                                break

                            if rec_out is not None:
                                rec_display = cv2.cvtColor(rec_out['color'], cv2.COLOR_RGB2BGR)
                                cv2.circle(rec_display, (30, 30), 10, (0, 0, 255), -1)
                                cv2.putText(rec_display, f"RECORDING {trial_id}", (50, 40), 
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                                cv2.imshow('Camera Preview', rec_display)

                                depth_in_meters = rec_out['depth'].astype(np.float32) * depth_scale
                                all_depth_frames.append(depth_in_meters)

                            elapsed = time.time() - loop_start
                            time.sleep(max(0, (1.0 / 30.0) - elapsed))
                    
                    elif key == ord('q'):
                        break
            
            finally:
                cv2.destroyAllWindows()
                realsense.stop(wait=True)
                robot.close() # 记得关闭连接

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--path', type=str, default='/home/showlab/gendp/gendp/outputs/danze_record')
    parser.add_argument('--serial', type=str, default='336222073740')
    parser.add_argument('--task', type=str, default='pick_and_place')
    parser.add_argument('--robot_ip', type=str, default='192.168.1.112')
    args = parser.parse_args()
    
    recorder = ManualRecorder(args.serial, args.path, args.task, args.robot_ip)
    recorder.run()