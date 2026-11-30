#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
import time
import argparse
import cv2
import numpy as np
import torch
import torchvision.transforms as transforms
import gxipy as gx  # 大恒相机SDK

# 导入 TensorRT 推理模块
try:
    from trt_inferer import TensorRTInferer, TensorRTUnavailable
except ImportError:
    TensorRTInferer, TensorRTUnavailable = None, Exception

# ====================== 命令行参数与基础配置 ======================
parser = argparse.ArgumentParser(description="Daheng Polarization Tool with TensorRT")
parser.add_argument('--mode', type=str, default='real', choices=['real', 'gray'],
                    help='设置颜色模式: real (彩色) 或 gray (灰度)')
args = parser.parse_args()

COLOR_MODE = args.mode
UNIFIED_SIZE = (256, 256)
IMG_WIDTH, IMG_HEIGHT = UNIFIED_SIZE

CHECKPOINT_PATH = "./checkpoints/checkpoint_epoch_100.pth"
TRT_ENGINE_PATH = "./optimized_model/polar_orin_nano_256.engine"

# 根据模式动态设置根目录
if COLOR_MODE == "real":
    S0_ROOT = "./S0_rgb"
    INFER_ROOT = "./infer_rgb"
else:
    S0_ROOT = "./S0_gray"
    INFER_ROOT = "./infer_gray"

# 自动创建目录
for root in [S0_ROOT, INFER_ROOT]:
    os.makedirs(os.path.join(root, "img"), exist_ok=True)
    os.makedirs(os.path.join(root, "video"), exist_ok=True)


# ====================== 工具函数 ======================
def get_next_index(path, prefix, ext):
    """根据文件夹内已有文件数量获取下一个序号"""
    files = [f for f in os.listdir(path) if f.startswith(prefix) and f.endswith(ext)]
    if not files: return 1
    indices = [int(f.split('_')[-1].split('.')[0]) for f in files if f.split('_')[-1].split('.')[0].isdigit()]
    return max(indices) + 1 if indices else 1

def draw_fps(img, fps_val):
    cv2.putText(img, f"FPS: {fps_val:.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    return img

def calculate_s0(polar_imgs):
    """计算S0偏振度图像"""
    if len(polar_imgs) < 4:
        return np.zeros((IMG_HEIGHT, IMG_WIDTH, 3), dtype=np.uint8)
    
    if COLOR_MODE == "real":
        imgs_f = [img.astype(np.float32) for img in polar_imgs]
        s0 = (imgs_f[0] + imgs_f[1] + imgs_f[2] + imgs_f[3]) / 2.0
        return np.clip(s0, 0, 255).astype(np.uint8)
    else:
        gray_imgs = [cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) for img in polar_imgs]
        s0_gray = (gray_imgs[0] + gray_imgs[1] + gray_imgs[2] + gray_imgs[3]) / 2.0
        s0_gray = np.clip(s0_gray, 0, 255).astype(np.uint8)
        return cv2.cvtColor(s0_gray, cv2.COLOR_GRAY2BGR)


# ====================== 推理引擎模块 ======================
class TorchInferer:
    """PyTorch 降级推理器"""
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
        
    def close(self):
        pass

def create_inferer():
    """工厂模式：优先加载 TensorRT，失败则回退 PyTorch"""
    if TensorRTInferer is not None and os.path.exists(TRT_ENGINE_PATH):
        try:
            inferer = TensorRTInferer(TRT_ENGINE_PATH)
            print(f"✅ TensorRT Engine Loaded: {TRT_ENGINE_PATH}")
            return inferer, True
        except TensorRTUnavailable as exc:
            print(f"⚠️ TensorRT unavailable, fallback to PyTorch: {exc}")
        except Exception as exc:
            print(f"⚠️ TensorRT engine load failed, fallback to PyTorch: {exc}")
    else:
        print(f"ℹ️ TensorRT engine not found, fallback to PyTorch: {TRT_ENGINE_PATH}")

    inferer = TorchInferer(CHECKPOINT_PATH)
    print("✅ PyTorch model loaded.")
    return inferer, False

def build_model_input(polar_imgs, normalize, use_fp16):
    """预处理：转换为Tensor"""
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
    """后处理：Tensor转BGR"""
    if output.dtype != np.float32:
        output = output.astype(np.float32)
    output = np.clip(output, 0.0, 1.0)
    img_bgr = cv2.cvtColor((output * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    
    if COLOR_MODE == "gray":
        img_bgr = cv2.cvtColor(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    return img_bgr


# ====================== 主程序 ======================
def main():
    print(f"\n=== Daheng Live Inference ===")
    print(f"Color Mode: {COLOR_MODE}")

    # 1. 准备模型与预处理
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    inferer, use_trt = create_inferer()
    use_fp16 = getattr(inferer, "uses_fp16", False)

    # 2. 初始化大恒相机
    print("📷 Initializing Daheng Camera...")
    device_manager = gx.DeviceManager()
    dev_num, _ = device_manager.update_device_list()
    if dev_num == 0:
        print("❌ No Daheng camera found.")
        return

    cam = device_manager.open_device_by_index(1)
    cam.TriggerMode.set(gx.GxSwitchEntry.OFF)
    cam.ExposureTime.set(10000.0)
    cam.Gain.set(10.0)
    cam.stream_on()

    bayer_pattern = cv2.COLOR_BAYER_BG2BGR 
    
    # 录像与FPS状态
    is_recording = False
    s0_writer, infer_writer = None, None
    frame_cnt = 0
    fps_val = 0.0
    t0 = time.time()

    print("\n✅ Ready.")
    print(f"AI Backend: {'TensorRT' if use_trt else 'PyTorch'}")
    print(" [S] Save Images | [V] Toggle Recording | [ESC/Q] Quit\n")

    try:
        while True:
            # --- 相机取流 ---
            raw_image = cam.data_stream[0].get_image()
            if raw_image is None: continue

            numpy_image = raw_image.get_numpy_array()
            if numpy_image is None: continue
            
            frame_cnt += 1

            # --- 极化阵列切片与真彩色转换 ---
            img_135 = cv2.cvtColor(numpy_image[0::2, 0::2], bayer_pattern)
            img_000 = cv2.cvtColor(numpy_image[0::2, 1::2], bayer_pattern)
            img_090 = cv2.cvtColor(numpy_image[1::2, 0::2], bayer_pattern)
            img_045 = cv2.cvtColor(numpy_image[1::2, 1::2], bayer_pattern)

            # --- 尺寸对齐 ---
            polar_imgs = [
                cv2.resize(img_000, UNIFIED_SIZE),
                cv2.resize(img_045, UNIFIED_SIZE),
                cv2.resize(img_090, UNIFIED_SIZE),
                cv2.resize(img_135, UNIFIED_SIZE)
            ]

            # --- 核心推理与计算 ---
            sync_s0_frame = calculate_s0(polar_imgs)

            try:
                model_input = build_model_input(polar_imgs, normalize, use_fp16)
                output = inferer.infer(model_input)
                sync_ai_frame = output_to_bgr(output)
            except Exception as exc:
                print(f"❌ Infer failed: {exc}")
                sync_ai_frame = np.zeros_like(sync_s0_frame)

            # --- FPS 统计 ---
            now = time.time()
            if now - t0 >= 1.0:
                fps_val = frame_cnt / (now - t0)
                frame_cnt = 0
                t0 = now

            # --- 界面绘制 ---
            show_s0 = sync_s0_frame.copy()
            show_ai = sync_ai_frame.copy()
            draw_fps(show_s0, fps_val)
            draw_fps(show_ai, fps_val)

            if is_recording:
                for f in [show_s0, show_ai]:
                    cv2.circle(f, (IMG_WIDTH - 30, 30), 10, (0, 0, 255), -1)

            cv2.imshow("1. Polar_S0 (Live)", show_s0)
            cv2.imshow(f"2. AI_Infer ({'TRT' if use_trt else 'PyTorch'})", show_ai)

            # --- 按键交互 ---
            key = cv2.waitKey(1) & 0xFF

            if key == ord('s'):
                idx = get_next_index(os.path.join(S0_ROOT, "img"), "snapshot", ".jpg")
                cv2.imwrite(os.path.join(S0_ROOT, "img", f"snapshot_{idx:03d}.jpg"), sync_s0_frame)
                cv2.imwrite(os.path.join(INFER_ROOT, "img", f"snapshot_{idx:03d}.jpg"), sync_ai_frame)
                print(f"📷 Saved index: {idx:03d}")

            elif key == ord('v'):
                if not is_recording:
                    idx = get_next_index(os.path.join(S0_ROOT, "video"), "record", ".avi")
                    fourcc = cv2.VideoWriter_fourcc(*'XVID')
                    record_fps = fps_val if fps_val > 1.0 else 20.0
                    
                    s0_writer = cv2.VideoWriter(
                        os.path.join(S0_ROOT, "video", f"record_{idx:03d}.avi"), fourcc, record_fps, UNIFIED_SIZE)
                    infer_writer = cv2.VideoWriter(
                        os.path.join(INFER_ROOT, "video", f"record_{idx:03d}.avi"), fourcc, record_fps, UNIFIED_SIZE)
                    
                    is_recording = True
                    print(f"🔴 Recording started: idx {idx:03d} at {record_fps:.1f} fps")
                else:
                    is_recording = False
                    s0_writer.release()
                    infer_writer.release()
                    print("⬜ Recording stopped")

            # 写入无水印的纯净帧
            if is_recording and s0_writer and infer_writer:
                s0_writer.write(sync_s0_frame)
                infer_writer.write(sync_ai_frame)

            if key == 27 or key == ord('q'):
                print("Exit requested.")
                break

    except KeyboardInterrupt:
        print("\n⏸️ Manually stopped")
    except Exception as e:
        print(f"\n❌ Error occurred: {e}")
    finally:
        print("⏳ Releasing resources...")
        if is_recording:
            if s0_writer: s0_writer.release()
            if infer_writer: infer_writer.release()
            
        if hasattr(inferer, "close"):
            inferer.close()
            
        cam.stream_off()
        cam.close_device()
        cv2.destroyAllWindows()
        print("✅ Safe exit.")

if __name__ == "__main__":
    main()