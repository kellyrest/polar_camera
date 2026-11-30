# -*- coding: utf-8 -*-
import os
import time
import mmap
import ctypes
from collections import deque
from ctypes import cast, POINTER

import cv2
import numpy as np
import torch
import torchvision.transforms as transforms

from MvImport.MvCameraControl_class import *
from MvImport.MvErrorDefine_const import *
from MvImport.CameraParams_header import *

from trt_inferer import TensorRTInferer, TensorRTUnavailable


UNIFIED_SIZE = (256, 256)
CHECKPOINT_PATH = "./checkpoints/checkpoint_epoch_100.pth"
TRT_ENGINE_PATH = "./optimized_model/polar_orin_nano_256.engine"
SAVE_ROOT = "./captured_data"

SHARED_MEM_NAME = "/polarization_shm"
IMG_WIDTH, IMG_HEIGHT = 256, 256
SINGLE_IMG_SIZE = IMG_WIDTH * IMG_HEIGHT * 3
SHARED_MEM_SIZE = 256 * 256 * 4 * 3 + 128

MAX_SYNC_DIFF_MS = 35.0
SYNC_LOG_INTERVAL = 30
HIK_QUEUE_MAX = 10
 

class ShmHeader(ctypes.Structure):
    _fields_ = [
        ("width", ctypes.c_int),
        ("height", ctypes.c_int),
        ("fps", ctypes.c_double),
        ("timestamp", ctypes.c_uint64),
        ("is_valid", ctypes.c_bool),
    ]


class HikCamera:
    def __init__(self):
        self.cam = MvCamera()
        self.is_open = False
        self.is_grabbing = False
        self.data_buf = None
        self.payload_size = 0
        self.frame_queue = deque(maxlen=HIK_QUEUE_MAX)
        self.last_sync_diff_ms = None

    def initialize(self):
        device_list = MV_CC_DEVICE_INFO_LIST()
        ret = MvCamera.MV_CC_EnumDevices(MV_GIGE_DEVICE, device_list)
        if ret != 0 or device_list.nDeviceNum == 0:
            print("No Hikvision GigE camera found.")
            return False

        st_device_info = cast(
            device_list.pDeviceInfo[0], POINTER(MV_CC_DEVICE_INFO)
        ).contents
        self.cam.MV_CC_CreateHandle(st_device_info)
        self.cam.MV_CC_OpenDevice(MV_ACCESS_Exclusive, 0)

        if st_device_info.nTLayerType == MV_GIGE_DEVICE:
            packet_size = self.cam.MV_CC_GetOptimalPacketSize()
            if packet_size > 0:
                self.cam.MV_CC_SetIntValue("GevSCPSPacketSize", packet_size)

        self.cam.MV_CC_SetEnumValue("GrabStrategy", 2)
        self.cam.MV_CC_SetEnumValue("TriggerMode", MV_TRIGGER_MODE_OFF)

        self.cam.MV_CC_SetIntValue("Width", 1280)
        self.cam.MV_CC_SetIntValue("Height", 1024)
        self.cam.MV_CC_SetBoolValue("AcquisitionFrameRateEnable", True)
        self.cam.MV_CC_SetFloatValue("AcquisitionFrameRate", 30.0)

        self.cam.MV_CC_SetEnumValue("ExposureAuto", 2)
        self.cam.MV_CC_SetEnumValue("BalanceWhiteAuto", 2)
        self.cam.MV_CC_SetEnumValue("GainAuto", 2)
        self.cam.MV_CC_SetBoolValue("GammaEnable", True)
        self.cam.MV_CC_SetFloatValue("Gamma", 0.8)

        st_param = MVCC_INTVALUE()
        self.cam.MV_CC_GetIntValue("PayloadSize", st_param)
        self.payload_size = st_param.nCurValue
        self.data_buf = (ctypes.c_ubyte * self.payload_size)()

        self.cam.MV_CC_StartGrabbing()
        self.is_grabbing = True
        self.is_open = True
        print("Hikvision camera initialized.")
        return True

    def update_queue(self):
        if not self.is_grabbing:
            return

        st_frame_info = MV_FRAME_OUT_INFO_EX()
        ctypes.memset(ctypes.byref(st_frame_info), 0, ctypes.sizeof(st_frame_info))
        ret = self.cam.MV_CC_GetOneFrameTimeout(
            ctypes.byref(self.data_buf), self.payload_size, st_frame_info, 10
        )
        if ret != 0:
            return

        width = st_frame_info.nWidth
        height = st_frame_info.nHeight
        raw = np.frombuffer(self.data_buf, dtype=np.uint8, count=width * height).reshape(
            height, width
        )
        frame = cv2.cvtColor(raw, cv2.COLOR_BAYER_BG2BGR)
        timestamp_ms = int(time.time() * 1e3)
        self.frame_queue.append((timestamp_ms, frame))

    def get_sync_frame(self, target_ts_ms):
        if not self.frame_queue:
            return None

        best_diff = float("inf")
        best_frame = None
        for ts_ms, frame in self.frame_queue:
            diff = abs(ts_ms - target_ts_ms)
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
        print("Hikvision camera closed.")


def get_shm_polar_images(shm_map):
    try:
        data = shm_map[ctypes.sizeof(ShmHeader) :]
        polar_imgs_bgr = []
        for i in range(4):
            start = i * SINGLE_IMG_SIZE
            img_rgb = np.frombuffer(
                data[start : start + SINGLE_IMG_SIZE], dtype=np.uint8
            ).reshape((IMG_HEIGHT, IMG_WIDTH, 3))
            polar_imgs_bgr.append(cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))
        return polar_imgs_bgr
    except Exception:
        return []


def calculate_s0(polar_imgs):
    if len(polar_imgs) < 4:
        return np.zeros((256, 256, 3), dtype=np.uint8)
    imgs_f = [img.astype(np.float32) for img in polar_imgs]
    s0 = (imgs_f[0] + imgs_f[1] + imgs_f[2] + imgs_f[3]) / 2.0
    return np.clip(s0, 0, 255).astype(np.uint8)


def draw_fps(img, fps_val):
    cv2.putText(
        img,
        f"FPS:{fps_val:.1f}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2,
    )
    return img


def draw_sync_diff(img, diff_ms):
    if diff_ms is None:
        return img
    cv2.putText(
        img,
        f"SyncDiff:{diff_ms:.1f}ms",
        (10, 58),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 255),
        2,
    )
    return img


class TorchInferer:
    def __init__(self, checkpoint_path):
        from models.transformer_net import PolarDescatteringNet

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.uses_fp16 = self.device.type == "cuda"
        self.model = PolarDescatteringNet(
            in_channels=12, out_channels=3, dim=64, depth=4, num_heads=8
        ).to(self.device)
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()
        if self.uses_fp16:
            self.model.half()

    def infer(self, model_input):
        with torch.no_grad():
            output = self.model(model_input.to(self.device))
            output = torch.clamp(output, 0, 1)
        return output.squeeze(0).permute(1, 2, 0).detach().cpu().numpy()


def build_model_input(polar_imgs, normalize, use_fp16):
    tensors = []
    for img in polar_imgs:
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        tensor = torch.from_numpy(img_rgb).permute(2, 0, 1)
        tensor = normalize(tensor)
        if use_fp16:
            tensor = tensor.half()
        tensors.append(tensor)
    return torch.cat(tensors, dim=0).unsqueeze(0)


def output_to_bgr(output):
    if output.dtype != np.float32:
        output = output.astype(np.float32)
    output = np.clip(output, 0.0, 1.0)
    return cv2.cvtColor((output * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)


def create_inferer():
    if os.path.exists(TRT_ENGINE_PATH):
        try:
            inferer = TensorRTInferer(TRT_ENGINE_PATH)
            print(f"TensorRT engine loaded: {TRT_ENGINE_PATH}")
            return inferer, True
        except TensorRTUnavailable as exc:
            print(f"TensorRT unavailable, fallback to PyTorch: {exc}")
        except Exception as exc:
            print(f"TensorRT engine load failed, fallback to PyTorch: {exc}")
    else:
        print(f"TensorRT engine not found, fallback to PyTorch: {TRT_ENGINE_PATH}")

    inferer = TorchInferer(CHECKPOINT_PATH)
    print("PyTorch model loaded.")
    return inferer, False


def main():
    for folder in ["hik_visible", "polar_s0", "ai_infer"]:
        os.makedirs(os.path.join(SAVE_ROOT, "img", folder), exist_ok=True)
        os.makedirs(os.path.join(SAVE_ROOT, "video", folder), exist_ok=True)

    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
    )

    inferer, use_trt = create_inferer()
    use_fp16 = getattr(inferer, "uses_fp16", False)

    MvCamera.MV_CC_Initialize()
    hik_cam = HikCamera()
    if not hik_cam.initialize():
        MvCamera.MV_CC_Finalize()
        return

    shm_fd = -1
    shm_map = None
    try:
        shm_path = "/dev/shm" + SHARED_MEM_NAME
        shm_fd = os.open(shm_path, os.O_RDONLY)
        shm_map = mmap.mmap(shm_fd, SHARED_MEM_SIZE, mmap.MAP_SHARED, mmap.PROT_READ)
        print("Shared memory attached.")
    except Exception:
        print("Failed to open shared memory.")
        hik_cam.close()
        MvCamera.MV_CC_Finalize()
        return

    last_ts = 0
    sync_hik_frame = None
    sync_s0_frame = None
    sync_ai_frame = None
    sync_diff_ms = None

    frame_cnt = 0
    t0 = time.time()
    fps_sync = 0.0
    sync_log_cnt = 0

    is_recording = False
    video_writers = []

    print("\n=== Strict sync mode ===")
    print(f"AI backend: {'TensorRT' if use_trt else 'PyTorch'}")
    print("S: save synced images | V: start/stop recording | ESC: quit")

    try:
        while True:
            new_synced_frame = False
            hik_cam.update_queue()
            header = ShmHeader.from_buffer_copy(shm_map[: ctypes.sizeof(ShmHeader)])

            if header.is_valid and header.timestamp != last_ts:
                last_ts = header.timestamp
                frame_cnt += 1

                polar_imgs = get_shm_polar_images(shm_map)
                if len(polar_imgs) != 4:
                    continue

                sync_hik_frame = hik_cam.get_sync_frame(header.timestamp)
                if sync_hik_frame is None:
                    if hik_cam.last_sync_diff_ms is not None:
                        print(
                            f"[sync] skip frame: hik-polar diff = "
                            f"{hik_cam.last_sync_diff_ms:.1f} ms > {MAX_SYNC_DIFF_MS:.1f} ms"
                        )
                    continue
                sync_diff_ms = hik_cam.last_sync_diff_ms

                sync_s0_frame = calculate_s0(polar_imgs)

                try:
                    model_input = build_model_input(polar_imgs, normalize, use_fp16)
                    if use_trt:
                        output = inferer.infer(model_input)
                    else:
                        output = inferer.infer(model_input)
                    sync_ai_frame = output_to_bgr(output)
                except Exception as exc:
                    print(f"[infer] failed: {exc}")
                    sync_ai_frame = np.zeros_like(sync_s0_frame)

                now = time.time()
                if now - t0 >= 1.0:
                    fps_sync = frame_cnt / (now - t0)
                    frame_cnt = 0
                    t0 = now

                new_synced_frame = True
                sync_log_cnt += 1
                if sync_log_cnt % SYNC_LOG_INTERVAL == 0 and sync_diff_ms is not None:
                    print(f"[sync] hik-polar diff = {sync_diff_ms:.1f} ms")

            if sync_hik_frame is not None:
                show_hik = cv2.resize(sync_hik_frame, UNIFIED_SIZE)
                show_s0 = sync_s0_frame.copy()
                show_ai = sync_ai_frame.copy()

                draw_fps(show_hik, fps_sync)
                draw_fps(show_s0, fps_sync)
                draw_fps(show_ai, fps_sync)
                draw_sync_diff(show_hik, sync_diff_ms)
                draw_sync_diff(show_s0, sync_diff_ms)
                draw_sync_diff(show_ai, sync_diff_ms)

                cv2.imshow("1. Hik_Visible (Sync)", show_hik)
                cv2.imshow("2. Polar_S0 (Sync)", show_s0)
                cv2.imshow("3. AI_Infer (Sync)", show_ai)

                key = cv2.waitKey(1) & 0xFF

                if key == ord("s"):
                    ts = int(time.time())
                    cv2.imwrite(f"{SAVE_ROOT}/img/hik_visible/h_{ts}.jpg", show_hik)
                    cv2.imwrite(f"{SAVE_ROOT}/img/polar_s0/s_{ts}.jpg", show_s0)
                    cv2.imwrite(f"{SAVE_ROOT}/img/ai_infer/i_{ts}.jpg", show_ai)
                    print(f"[save] synced images saved: {ts}")

                elif key == ord("v"):
                    if not is_recording:
                        fourcc = cv2.VideoWriter_fourcc(*"XVID")
                        ts = int(time.time())
                        record_fps = fps_sync if fps_sync > 1.0 else 20.0
                        paths = [
                            f"{SAVE_ROOT}/video/hik_visible/v_{ts}.avi",
                            f"{SAVE_ROOT}/video/polar_s0/v_{ts}.avi",
                            f"{SAVE_ROOT}/video/ai_infer/v_{ts}.avi",
                        ]
                        video_writers = [
                            cv2.VideoWriter(path, fourcc, record_fps, UNIFIED_SIZE)
                            for path in paths
                        ]
                        is_recording = True
                        print(f"[video] recording started at {record_fps:.1f} fps")
                    else:
                        for writer in video_writers:
                            writer.release()
                        is_recording = False
                        print("[video] recording stopped")

                if is_recording and new_synced_frame and len(video_writers) == 3:
                    video_writers[0].write(show_hik)
                    video_writers[1].write(show_s0)
                    video_writers[2].write(show_ai)

                if key == 27:
                    print("Exit requested.")
                    break

    except KeyboardInterrupt:
        pass
    finally:
        if is_recording:
            for writer in video_writers:
                writer.release()
        if hasattr(inferer, "close"):
            inferer.close()
        hik_cam.close()
        MvCamera.MV_CC_Finalize()
        if shm_map is not None:
            shm_map.close()
        if shm_fd >= 0:
            os.close(shm_fd)
        cv2.destroyAllWindows()
        print("Resources released.")


if __name__ == "__main__":
    main()