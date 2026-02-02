import os
import time
import numpy as np
import cv2
from multiprocessing.managers import SharedMemoryManager
from gendp.real_world.single_realsense import SingleRealsense

def record_teleop_session(duration=3, output_dir='./outputs/danze_record'):
    # 1. 创建文件夹
    os.makedirs(output_dir, exist_ok=True)


    # 2. 获取相机序列号
    serials = SingleRealsense.get_connected_devices_serial()
    if not serials:
        print("未检测到Realsense设备")
        return
    print(f"检测到的Realsense设备序列号: {serials}")
    serial_number = serials[2] # 使用第一个相机
    video_path = os.path.join(output_dir, 'color.mp4')
    depth_output_path = os.path.join(output_dir, 'depth.npy')
    all_depth_frames = []

    with SharedMemoryManager() as shm_manager:
        # 3. 初始化相机进程
        with SingleRealsense(
            shm_manager=shm_manager,
            serial_number=serial_number,
            enable_color=True,
            enable_depth=True, # 必须开启
            capture_fps=30,
            put_fps=30,
            resolution=(640, 360)
        ) as realsense:
            
            intrinsics = realsense.get_intrinsics()
            print("相机内参矩阵:")
            print(intrinsics)
            
            print(f"准备就绪，开始录制 {duration} 秒...")

            depth_scale = realsense.get_depth_scale()
            
            # 4. 开启彩色视频录制 (调用类内内置的 video_recorder)
            realsense.start_recording(video_path)
            
            start_time = time.time()
            
            try:
                while (time.time() - start_time) < duration:
                    # 从环形缓冲区获取最新的一帧
                    # get() 返回的是包含 color, depth, timestamp 等的字典
                    out = realsense.get()
                    
                    if out is not None:


                        depth_raw = out['depth']  # 获取深度图
                        depth_in_meters = depth_raw.astype(np.float32) * depth_scale  # 转换为米单位
                        all_depth_frames.append(depth_in_meters)
                    
                    # 稍微休眠以匹配 FPS，避免重复拉取同一帧
                    time.sleep(1/35) 
                
            finally:
                # 6. 停止录制并清理
                realsense.stop_recording()

            if len(all_depth_frames) > 0:
                all_depth_array = np.stack(all_depth_frames, axis=0)  # (N, H, W)
                print(f"捕获到 {all_depth_array.shape[0]} 帧深度图，形状: {all_depth_array.shape}")
                np.save(depth_output_path, all_depth_array)
                print(f"深度图序列已保存到 {depth_output_path}")
            else:
                print("未捕获到任何深度图帧。")

def read_depth_npy(depth_npy_path):
    depth_data = np.load(depth_npy_path)  # (N, H, W)
    print(f"加载的深度数据形状: {depth_data.shape}")
    for i in range(depth_data.shape[0]):
        depth_frame = depth_data[i]
        depth_visual = cv2.normalize(depth_frame, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        depth_colored = cv2.applyColorMap(depth_visual, cv2.COLORMAP_JET)
        cv2.imshow('Depth Frame', depth_colored)
        cv2.waitKey(100)  # 显示每帧100ms
    cv2.destroyAllWindows()

def read_depth_one_frame(depth_npy_path, frame_index=0):
    depth_data = np.load(depth_npy_path)  # (N, H, W)
    if frame_index < 0 or frame_index >= depth_data.shape[0]:
        print("帧索引超出范围")
        return
    depth_frame = depth_data[frame_index]
    depth_visual = cv2.normalize(depth_frame, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    depth_colored = cv2.applyColorMap(depth_visual, cv2.COLORMAP_JET)
    cv2.imshow('Depth Frame', depth_colored)
    #20 seconds display
    cv2.waitKey(20000)
    cv2.destroyAllWindows()




if __name__ == '__main__':
    # record_teleop_session(duration=5) # 录制3秒
    read_depth_npy('/home/showlab/gendp/gendp/outputs/danze_record/depth.npy') # 读取并显示深度图序列
    # read_depth_one_frame('./outputs/danze_record/depth.npy', frame_index=48) # 读取并显示单帧
