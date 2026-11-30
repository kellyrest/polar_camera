import os
import ctypes
import mmap
import cv2
import numpy as np
import torch
import time
import argparse
import torchvision.transforms as transforms


# ====================== 命令行参数解析 ======================
parser = argparse.ArgumentParser(description="Polarization Image Processing Tool")
parser.add_argument('--mode', type=str, default='real', choices=['real', 'gray'],
                    help='设置颜色模式: real (彩色) 或 gray (灰度)')
args = parser.parse_args()

COLOR_MODE = args.mode

# ====================== 基础配置（与show.py严格同步） ======================
SHARED_MEM_NAME = "/polarization_shm"
SHARED_MEM_SIZE = 256 * 256 * 4 * 3 + 128  # RGB格式：4路×3通道 + 数据头
IMG_WIDTH = 256
IMG_HEIGHT = 256
NUM_POLAR_IMGS = 4
SINGLE_IMG_SIZE = IMG_WIDTH * IMG_HEIGHT * 3  # RGB单帧大小
CHECKPOINT_PATH = "/home/nvidia/Desktop/camera/camera_py/Tscatter/checkpoints/checkpoint_epoch_100.pth"

# 根据模式动态设置根目录
if COLOR_MODE == "real":
    S0_ROOT = "./S0_rgb"
    INFER_ROOT = "./infer_rgb"
else:
    S0_ROOT = "./S0_gray"
    INFER_ROOT = "./infer_gray"

# 创建子目录结构
for root in [S0_ROOT, INFER_ROOT]:
    for sub in ["img", "video"]:
        os.makedirs(os.path.join(root, sub), exist_ok=True)


# ====================== 共享内存结构（与show.py/C++严格一致） ======================
class ShmHeader(ctypes.Structure):
    _fields_ = [
        ("width", ctypes.c_int),
        ("height", ctypes.c_int),
        ("fps", ctypes.c_double),
        ("timestamp", ctypes.c_uint64),
        ("is_valid", ctypes.c_bool)
    ]


HEADER_SIZE = ctypes.sizeof(ShmHeader)
IMG_DATA_OFFSET = HEADER_SIZE


# ====================== FPS 计数器（滑动窗口平均） ======================
class FPSCounter:
    def __init__(self, window_size=30):
        self.window_size = window_size
        self.timestamps = []
        self.fps = 0

    def update(self):
        current_time = time.time()
        self.timestamps.append(current_time)
        if len(self.timestamps) > self.window_size:
            self.timestamps.pop(0)
        if len(self.timestamps) >= 2:
            total_duration = self.timestamps[-1] - self.timestamps[0]
            self.fps = len(self.timestamps) / total_duration
        return int(self.fps)


# ====================== 工具函数 ======================
def get_next_index(path, prefix, ext):
    """根据文件夹内已有文件数量获取下一个序号"""
    files = [f for f in os.listdir(path) if f.startswith(prefix) and f.endswith(ext)]
    if not files:
        return 1
    indices = []
    for f in files:
        try:
            num = int(f.split('_')[-1].split('.')[0])
            indices.append(num)
        except:
            continue
    return max(indices) + 1 if indices else 1


# ====================== 读取偏振图像（关键修复：RGB→BGR转换） ======================
def read_polar_images(shm_map):
    """
    从共享内存读取4路偏振图像
    关键：C++写入的是RGB格式，必须转为BGR才能正确显示和处理
    """
    data = shm_map[IMG_DATA_OFFSET:]
    polar_imgs_bgr = []

    for i in range(NUM_POLAR_IMGS):
        start = i * SINGLE_IMG_SIZE
        end = start + SINGLE_IMG_SIZE
        img_data = np.frombuffer(data[start:end], dtype=np.uint8)

        # 【关键修复】C++写入的是RGB，转为BGR
        img_rgb = img_data.reshape((IMG_HEIGHT, IMG_WIDTH, 3))
        img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        polar_imgs_bgr.append(img_bgr)

    return polar_imgs_bgr


# ====================== S0 计算（基于BGR图像） ======================
def calculate_s0(polar_imgs_bgr):
    """
    计算S0偏振度图像
    输入：BGR格式的4路偏振图像列表
    """
    if COLOR_MODE == "real":
        # 彩色模式：先转float计算，保持彩色
        # 注意：这里直接对BGR计算，结果也是BGR格式
        imgs_f = [img.astype(np.float32) for img in polar_imgs_bgr]
        s0 = (imgs_f[0] + imgs_f[1] + imgs_f[2] + imgs_f[3]) / 2.0
        return np.clip(s0, 0, 255).astype(np.uint8)
    else:
        # 灰度模式：转灰度后计算
        gray_imgs = [cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
                     for img in polar_imgs_bgr]
        s0_gray = (gray_imgs[0] + gray_imgs[1] + gray_imgs[2] + gray_imgs[3]) / 2.0
        s0_gray = np.clip(s0_gray, 0, 255).astype(np.uint8)
        return cv2.cvtColor(s0_gray, cv2.COLOR_GRAY2BGR)


# ====================== 模型推理（保留性能优化） ======================
def load_model(device):
    from models.transformer_net import PolarDescatteringNet
    model = PolarDescatteringNet(in_channels=12, out_channels=3, dim=64, depth=4, num_heads=8).to(device)
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    # 推理加速配置
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False
        model.half()  # FP16推理
    return model


# 纯OpenCV预处理（输入BGR，转RGB给模型，与训练时一致）
def preprocess(polar_imgs_bgr, device=None):
    """
    预处理：BGR输入 → RGB归一化 → Tensor
    注意：模型训练时用的是RGB，所以需要转换
    """
    tensors = []
    for img_bgr in polar_imgs_bgr:
        # BGR → RGB（模型训练时用的RGB）
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        # Resize
        # 归一化：/255 -> 减0.5 -> 除0.5
        img_float = img_rgb.astype(np.float32) / 255.0
        img_float = torch.from_numpy(img_float).permute(2, 0, 1)
        img_float = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])(img_float)
        # HWC → CHW
        # img_tensor = torch.from_numpy(img_float).permute(2, 0, 1)
        img_tensor = img_float
        # GPU推理则转FP16
        if device.type == "cuda":
            img_tensor = img_tensor.half()
        tensors.append(img_tensor)
    return torch.cat(tensors, dim=0).unsqueeze(0).to(device)


# 后处理（模型输出RGB → BGR显示）
def post_process(output, h, w, device=None):
    """
    后处理：模型输出是RGB格式，转为BGR用于显示
    """
    output = torch.clamp(output, 0.0, 1.0)
    # 转CPU + 格式转换（模型输出RGB）
    img_rgb = output.squeeze().cpu().permute(1, 2, 0).numpy()
    img_rgb = (img_rgb * 255).astype(np.uint8)
    # RGB → BGR（用于OpenCV显示）
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    # CPU推理兼容
    if device.type == "cpu" and (img_bgr.shape[0] != h or img_bgr.shape[1] != w):
        img_bgr = cv2.resize(img_bgr, (w, h), interpolation=cv2.INTER_LINEAR)
    # 灰度模式处理
    if COLOR_MODE == "gray":
        img_bgr = cv2.cvtColor(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    return img_bgr


# ====================== 主程序 ======================
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 启动成功 | 设备: {device} | 颜色模式: {COLOR_MODE}")
    print(f"   目录: {S0_ROOT}/ 和 {INFER_ROOT}/")
    print("   【颜色修复】已正确转换 RGB→BGR")

    # 加载模型
    model = load_model(device)

    # 共享内存连接
    shm_path = f"/dev/shm{SHARED_MEM_NAME}"
    if not os.path.exists(shm_path):
        print("❌ 无法找到共享内存，请检查采集程序是否运行")
        return

    shm_fd = os.open(shm_path, os.O_RDONLY)
    shm_map = mmap.mmap(shm_fd, SHARED_MEM_SIZE, mmap.MAP_SHARED, mmap.PROT_READ)

    fps_counter = FPSCounter()
    is_recording = False
    s0_writer, infer_writer = None, None
    last_ts = 0

    print("\n✅ 程序就绪，操作说明:")
    print("   [S] - 保存单帧图像到 img/ 目录")
    print("   [V] - 开始/停止录制视频到 video/ 目录")
    print("   [ESC] - 退出程序\n")

    try:
        with torch.no_grad():
            while True:
                header = ShmHeader.from_buffer_copy(shm_map[:HEADER_SIZE])
                if not header.is_valid or header.timestamp == last_ts:
                    time.sleep(0.001)
                    continue
                last_ts = header.timestamp

                # 【关键修复】读取并转换4张偏振图（RGB→BGR）
                polar_imgs_bgr = read_polar_images(shm_map)

                # 计算 S0（基于BGR图像）
                s0_raw = calculate_s0(polar_imgs_bgr)

                # 模型推理（BGR→RGB预处理，输出→BGR后处理）
                model_in = preprocess(polar_imgs_bgr, device=device)
                infer_raw = post_process(model(model_in), IMG_HEIGHT, IMG_WIDTH, device=device)

                # 界面显示准备
                fps = fps_counter.update()
                s0_show = s0_raw.copy()
                infer_show = infer_raw.copy()

                # 绘制FPS和录制状态
                for frame in [s0_show, infer_show]:
                    cv2.putText(frame, f"FPS: {fps}", (15, 35),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                    if is_recording:
                        cv2.circle(frame, (IMG_WIDTH - 30, 30), 10, (0, 0, 255), -1)
                        cv2.putText(frame, "REC", (IMG_WIDTH - 80, 40),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

                cv2.imshow("S0 Output", s0_show)
                cv2.imshow("AI Infer", infer_show)

                key = cv2.waitKey(1) & 0xFF

                # --- [S] 保存单帧图像 ---
                if key == ord('s'):
                    img_idx = get_next_index(os.path.join(S0_ROOT, "img"), "snapshot", ".png")
                    cv2.imwrite(os.path.join(S0_ROOT, "img", f"snapshot_{img_idx:03d}.png"), s0_raw)
                    cv2.imwrite(os.path.join(INFER_ROOT, "img", f"snapshot_{img_idx:03d}.png"), infer_raw)
                    print(f"📷 已保存图像序号: {img_idx:03d}")

                # --- [V] 录制视频开关 ---
                elif key == ord('v'):
                    if not is_recording:
                        vid_idx = get_next_index(os.path.join(S0_ROOT, "video"), "record", ".avi")
                        fourcc = cv2.VideoWriter_fourcc(*'MJPG')
                        fps_val = header.fps if 5 < header.fps <= 60 else 30
                        s0_writer = cv2.VideoWriter(
                            os.path.join(S0_ROOT, "video", f"record_{vid_idx:03d}.avi"),
                            fourcc, fps_val, (IMG_WIDTH, IMG_HEIGHT))
                        infer_writer = cv2.VideoWriter(
                            os.path.join(INFER_ROOT, "video", f"record_{vid_idx:03d}.avi"),
                            fourcc, fps_val, (IMG_WIDTH, IMG_HEIGHT))
                        is_recording = True
                        print(f"🔴 开始录制视频序号: {vid_idx:03d}")
                    else:
                        is_recording = False
                        if s0_writer:
                            s0_writer.release()
                        if infer_writer:
                            infer_writer.release()
                        s0_writer, infer_writer = None, None
                        print("⬜ 录制已停止")

                # 写入视频帧
                if is_recording and s0_writer and s0_writer.isOpened():
                    s0_writer.write(s0_show)
                    infer_writer.write(infer_show)

                # --- [ESC] 退出 ---
                if key == 27:
                    break

    except KeyboardInterrupt:
        print("\n⏸️ 手动停止")
    finally:
        if s0_writer:
            s0_writer.release()
        if infer_writer:
            infer_writer.release()
        if 'shm_map' in locals():
            shm_map.close()
        if 'shm_fd' in locals():
            os.close(shm_fd)
        cv2.destroyAllWindows()
        print("✅ 程序已安全退出")


if __name__ == "__main__":
    main()