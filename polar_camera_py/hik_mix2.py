# -*- coding: utf-8 -*-
import os
import time
import cv2
import numpy as np
import torch
import mmap
import ctypes
import torchvision.transforms as transforms
from collections import deque
from ctypes import cast, POINTER

# 导入海康 SDK 模块
from MvImport.MvCameraControl_class import *
from MvImport.MvErrorDefine_const import *
from MvImport.CameraParams_header import *

# ====================== 统一配置 ======================
UNIFIED_SIZE = (256, 256)
CHECKPOINT_PATH = "/home/nvidia/Desktop/camera/camera_py/Tscatter/checkpoints/checkpoint_epoch_100.pth"
SAVE_ROOT = "./captured_data"

# 共享内存配置
SHARED_MEM_NAME = "/polarization_shm"
IMG_WIDTH, IMG_HEIGHT = 256, 256
SINGLE_IMG_SIZE = IMG_WIDTH * IMG_HEIGHT * 3
SHARED_MEM_SIZE = 256 * 256 * 4 * 3 + 128

# 帧缓存队列配置（解决帧率差）
HIK_QUEUE_MAX = 10  # 缓存最近10张海康帧，用于时间戳匹配
MAX_SYNC_DIFF_MS = 35.0
SYNC_LOG_INTERVAL = 30

# ====================== 结构体定义 ======================
class ShmHeader(ctypes.Structure):
    _fields_ = [
        ("width", ctypes.c_int),
        ("height", ctypes.c_int),
        ("fps", ctypes.c_double),
        ("timestamp", ctypes.c_uint64),
        ("is_valid", ctypes.c_bool)
    ]

# ====================== 海康相机驱动类 ======================
class HikCamera:
    def __init__(self):
        self.cam = MvCamera()
        self.is_open = False
        self.is_grabbing = False
        self.data_buf = None
        self.payload_size = 0
        self.frame_queue = deque(maxlen=HIK_QUEUE_MAX)  # 帧缓存队列
        self.last_sync_diff_ms = None

    def initialize(self):
        device_list = MV_CC_DEVICE_INFO_LIST()
        ret = MvCamera.MV_CC_EnumDevices(MV_GIGE_DEVICE, device_list)
        if ret != 0 or device_list.nDeviceNum == 0:
            print("未找到海康网口相机!")
            return False

        stDeviceInfo = cast(device_list.pDeviceInfo[0], POINTER(MV_CC_DEVICE_INFO)).contents
        self.cam.MV_CC_CreateHandle(stDeviceInfo)
        self.cam.MV_CC_OpenDevice(MV_ACCESS_Exclusive, 0)

        # GigE 网口MTU优化
        if stDeviceInfo.nTLayerType == MV_GIGE_DEVICE:
            packet_size = self.cam.MV_CC_GetOptimalPacketSize()
            if packet_size > 0:
                self.cam.MV_CC_SetIntValue("GevSCPSPacketSize", packet_size)

        # 低延迟：取最新帧，消除积压
        self.cam.MV_CC_SetEnumValue("GrabStrategy", 2)
        self.cam.MV_CC_SetEnumValue("TriggerMode", MV_TRIGGER_MODE_OFF)

        # 强制降分辨率+固定30fps
        self.cam.MV_CC_SetIntValue("Width", 1280)
        self.cam.MV_CC_SetIntValue("Height", 1024)
        self.cam.MV_CC_SetBoolValue("AcquisitionFrameRateEnable", True)
        self.cam.MV_CC_SetFloatValue("AcquisitionFrameRate", 30.0)

        # 色彩校正
        self.cam.MV_CC_SetEnumValue("ExposureAuto", 2)
        self.cam.MV_CC_SetEnumValue("BalanceWhiteAuto", 2)
        self.cam.MV_CC_SetEnumValue("GainAuto", 2)
        self.cam.MV_CC_SetBoolValue("GammaEnable", True)
        self.cam.MV_CC_SetFloatValue("Gamma", 0.8)

        # 分配缓冲区
        stParam = MVCC_INTVALUE()
        self.cam.MV_CC_GetIntValue("PayloadSize", stParam)
        self.payload_size = stParam.nCurValue
        self.data_buf = (ctypes.c_ubyte * self.payload_size)()

        self.cam.MV_CC_StartGrabbing()
        self.is_grabbing = True
        self.is_open = True
        print("海康相机初始化成功 (同步模式)")
        return True

    def update_queue(self):
        """持续读取海康帧，存入缓存队列"""
        if not self.is_grabbing:
            return

        stFrameInfo = MV_FRAME_OUT_INFO_EX()
        ctypes.memset(ctypes.byref(stFrameInfo), 0, ctypes.sizeof(stFrameInfo))
        ret = self.cam.MV_CC_GetOneFrameTimeout(ctypes.byref(self.data_buf), self.payload_size, stFrameInfo, 10)
        if ret != 0:
            return

        w = stFrameInfo.nWidth
        h = stFrameInfo.nHeight
        raw = np.frombuffer(self.data_buf, dtype=np.uint8, count=w*h).reshape(h, w)
        frame = cv2.cvtColor(raw, cv2.COLOR_BAYER_BG2BGR)
        ts = int(time.time() * 1e3)  # 共享内存侧使用毫秒时间戳，这里统一到毫秒

        # 存入队列：(时间戳, 图像帧)
        self.frame_queue.append((ts, frame))

    def get_sync_frame(self, target_ts):
        """根据目标时间戳，匹配最接近的海康帧（核心同步逻辑）"""
        if not self.frame_queue:
            return None

        # 找时间戳差值最小的帧
        best_diff = float('inf')
        best_frame = None
        for ts, frame in self.frame_queue:
            diff = abs(ts - target_ts)
            if diff < best_diff:
                best_diff = diff
                best_frame = frame

        if best_frame is None or best_diff > MAX_SYNC_DIFF_MS:
            self.last_sync_diff_ms = None if best_frame is None else best_diff
            return None

        self.last_sync_diff_ms = best_diff
        return best_frame

    def close(self):
        if self.is_grabbing:
            self.cam.MV_CC_StopGrabbing()
        if self.is_open:
            self.cam.MV_CC_CloseDevice()
            self.cam.MV_CC_DestroyHandle()
        print("相机已安全关闭")

# ====================== 偏振数据处理 ======================
def get_shm_polar_images(shm_map):
    try:
        data = shm_map[ctypes.sizeof(ShmHeader):]
        polar_imgs_bgr = []
        for i in range(4):
            start = i * SINGLE_IMG_SIZE
            img_rgb = np.frombuffer(data[start:start+SINGLE_IMG_SIZE], dtype=np.uint8).reshape((IMG_HEIGHT, IMG_WIDTH, 3))
            polar_imgs_bgr.append(cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))
        return polar_imgs_bgr
    except:
        return []

def calculate_s0(polar_imgs):
    if len(polar_imgs) < 4:
        return np.zeros((256,256,3), dtype=np.uint8)
    imgs_f = [img.astype(np.float32) for img in polar_imgs]
    s0 = (imgs_f[0] + imgs_f[1] + imgs_f[2] + imgs_f[3]) / 2.0
    return np.clip(s0, 0, 255).astype(np.uint8)

# 绘制左上角帧率文字
def draw_fps(img, fps_val):
    cv2.putText(img, f"FPS:{fps_val:.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
    return img

# ====================== 主程序（严格帧同步版） ======================
def main():
    # 目录初始化
    for d in ["hik_visible", "polar_s0", "ai_infer"]:
        os.makedirs(os.path.join(SAVE_ROOT, "img", d), exist_ok=True)
        os.makedirs(os.path.join(SAVE_ROOT, "video", d), exist_ok=True)

    # 设备与模型加载
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    try:
        from models.transformer_net import PolarDescatteringNet
        model = PolarDescatteringNet(in_channels=12, out_channels=3, dim=64, depth=4, num_heads=8).to(device)
        checkpoint = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        if device.type == "cuda":
            model.half()
        print("AI模型加载成功")
    except Exception as e:
        print(f"模型加载失败: {e}")
        return

    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    # 初始化海康相机
    MvCamera.MV_CC_Initialize()
    hik_cam = HikCamera()
    if not hik_cam.initialize():
        MvCamera.MV_CC_Finalize()
        return

    # 初始化共享内存
    try:
        shm_path = "/dev/shm" + SHARED_MEM_NAME
        shm_fd = os.open(shm_path, os.O_RDONLY)
        shm_map = mmap.mmap(shm_fd, SHARED_MEM_SIZE, mmap.MAP_SHARED, mmap.PROT_READ)
        print("共享内存连接成功")
    except:
        print("共享内存打开失败")
        hik_cam.close()
        return

    # 全局同步变量
    last_ts = 0
    sync_hik_frame = None
    sync_s0_frame = None
    sync_ai_frame = None
    sync_diff_ms = None

    # 帧率统计
    frame_cnt = 0
    t0 = time.time()
    fps_sync = 0.0
    sync_log_cnt = 0

    # 录像变量
    is_recording = False
    video_writers = []

    print("\n=== 【严格帧同步模式】运行成功 ===")
    print("✅ 海康/S0/AI帧率完全一致")
    print("✅ 截图/视频帧一一对应")
    print("S: 同步截图  |  V: 同步录像  |  ESC: 退出")

    try:
        while True:
            new_synced_frame = False
            # 1. 持续更新海康帧缓存（后台预存，用于同步匹配）
            hik_cam.update_queue()

            # 2. 读取偏振共享内存（主时钟源）
            header = ShmHeader.from_buffer_copy(shm_map[:ctypes.sizeof(ShmHeader)])

            # 3. 只有偏振更新时，才执行一次完整同步（核心：帧率由偏振决定，三者完全对齐）
            if header.is_valid and header.timestamp != last_ts:
                last_ts = header.timestamp
                frame_cnt += 1

                # 3.1 读取偏振4通道图
                polar_imgs = get_shm_polar_images(shm_map)
                if len(polar_imgs) != 4:
                    continue

                # 3.2 匹配海康帧（按偏振时间戳精准对齐）
                sync_hik_frame = hik_cam.get_sync_frame(header.timestamp)
                if sync_hik_frame is None:
                    if hik_cam.last_sync_diff_ms is not None:
                        print(f"[sync] skip frame: hik-polar diff = {hik_cam.last_sync_diff_ms:.1f} ms > {MAX_SYNC_DIFF_MS:.1f} ms")
                    continue
                sync_diff_ms = hik_cam.last_sync_diff_ms

                # 3.3 生成S0图
                sync_s0_frame = calculate_s0(polar_imgs)

                # 3.4 AI推理（同步执行）
                try:
                    tensors = []
                    for img in polar_imgs:
                        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                        t = torch.from_numpy(img_rgb).permute(2, 0, 1)
                        t = normalize(t)
                        if device.type == "cuda":
                            t = t.half()
                        tensors.append(t)

                    with torch.no_grad():
                        model_in = torch.cat(tensors, dim=0).unsqueeze(0).to(device)
                        out = model(model_in)
                        out = torch.clamp(out, 0, 1).squeeze().cpu().permute(1, 2, 0).numpy()
                        sync_ai_frame = cv2.cvtColor((out * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
                except:
                    sync_ai_frame = np.zeros_like(sync_s0_frame)

                # 3.5 计算同步帧率（三者统一帧率）
                now = time.time()
                if now - t0 >= 1.0:
                    fps_sync = frame_cnt / (now - t0)
                    frame_cnt = 0
                    t0 = now

                new_synced_frame = True
                sync_log_cnt += 1
                if sync_log_cnt % SYNC_LOG_INTERVAL == 0 and sync_diff_ms is not None:
                    print(f"[sync] hik-polar diff = {sync_diff_ms:.1f} ms")

            # 4. 统一显示（无新帧则保持上一帧，永不闪烁）
            if sync_hik_frame is not None:
                show_hik = cv2.resize(sync_hik_frame, UNIFIED_SIZE)
                show_s0 = sync_s0_frame.copy()
                show_ai = sync_ai_frame.copy()

                # 绘制统一帧率（三者帧率完全一致）
                draw_fps(show_hik, fps_sync)
                draw_fps(show_s0, fps_sync)
                draw_fps(show_ai, fps_sync)

                cv2.imshow("1. Hik_Visible (Sync)", show_hik)
                cv2.imshow("2. Polar_S0 (Sync)", show_s0)
                cv2.imshow("3. AI_Infer (Sync)", show_ai)

                # 5. 按键交互
                key = cv2.waitKey(1) & 0xFF

                # 同步截图：一次按键保存3张严格对应的帧
                if key == ord('s'):
                    t = int(time.time())
                    cv2.imwrite(f"{SAVE_ROOT}/img/hik_visible/h_{t}.jpg", show_hik)
                    cv2.imwrite(f"{SAVE_ROOT}/img/polar_s0/s_{t}.jpg", show_s0)
                    cv2.imwrite(f"{SAVE_ROOT}/img/ai_infer/i_{t}.jpg", show_ai)
                    print(f"✅ 同步截图完成 | 时间戳: {t}")

                # 同步录像：每次偏振帧写入一帧，三个视频帧数量100%一致
                elif key == ord('v'):
                    if not is_recording:
                        fourcc = cv2.VideoWriter_fourcc(*'XVID')
                        t = int(time.time())
                        paths = [
                            f"{SAVE_ROOT}/video/hik_visible/v_{t}.avi",
                            f"{SAVE_ROOT}/video/polar_s0/v_{t}.avi",
                            f"{SAVE_ROOT}/video/ai_infer/v_{t}.avi"
                        ]
                        video_writers = [cv2.VideoWriter(p, fourcc, 20.0, UNIFIED_SIZE) for p in paths]
                        is_recording = True
                        print("🔴 开始同步录制（帧完全对齐）")
                    else:
                        for w in video_writers:
                            w.release()
                        is_recording = False
                        print("⬜ 停止同步录制")

                # 录像写入（严格帧同步）
                if is_recording and new_synced_frame and len(video_writers) == 3:
                    video_writers[0].write(show_hik)
                    video_writers[1].write(show_s0)
                    video_writers[2].write(show_ai)

                if key == 27:
                    print("退出...")
                    break

    except KeyboardInterrupt:
        pass
    finally:
        # 安全释放资源wo
        if is_recording:
            for w in video_writers:
                w.release()
        hik_cam.close()
        MvCamera.MV_CC_Finalize()
        shm_map.close()
        os.close(shm_fd)
        cv2.destroyAllWindows()
        print("资源已全部释放")

if __name__ == "__main__":
    main()