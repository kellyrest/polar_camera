import os
import ctypes
import mmap
import cv2
import numpy as np
import torch
import torchvision.transforms as transforms
from models.transformer_net import PolarDescatteringNet
import time

# -------------------------- 核心控制 --------------------------
MODE = "save_video"  # show:窗口显示 / save_video:仅保存视频
# -------------------------- 帧率文字配置 --------------------------
FPS_TEXT_POS = (15, 40)
FPS_FONT = cv2.FONT_HERSHEY_SIMPLEX
FPS_FONT_SIZE = 1.2
FPS_FONT_THICK = 3
FPS_FONT_COLOR = (255, 255, 255)
FPS_FONT_SHADOW = (0, 0, 0)
# -------------------------- 共享内存/视频配置 --------------------------
SHARED_MEM_NAME = "/polarization_shm"
SHARED_MEM_SIZE = 640 * 480 * 4 * 3 + 128
IMG_WIDTH = 640
IMG_HEIGHT = 480
NUM_POLAR_IMGS = 4
SINGLE_IMG_SIZE = IMG_WIDTH * IMG_HEIGHT * 3
CHECKPOINT_PATH = "./checkpoints/checkpoint_epoch_100.pth"
INFER_IMAGE_SIZE = 256
VIDEO_SAVE_PATH = "./polar_descattering_result.avi"
CONSOLE_FPS_INTERVAL = 0.5

# -------------------------- 数据处理 --------------------------
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((INFER_IMAGE_SIZE, INFER_IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])

def load_model(checkpoint_path, device):
    model = PolarDescatteringNet(in_channels=12, out_channels=3, dim=64, depth=4, num_heads=8).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    return model

def post_process_output(output_tensor, target_h, target_w):
    output_tensor = torch.clamp(output_tensor.detach().cpu(), 0.0, 1.0)
    
    img_np = output_tensor.mul(255).byte().permute(1, 2, 0).numpy()
    img_np = cv2.resize(img_np, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    img_np = cv2.cvtColor(img_np,cv2.COLOR_BGR2GRAY)
    
    return img_np

def preprocess_polar_imgs(polar_imgs, transform, device):
    processed_imgs = [transform(img) for img in polar_imgs]
    return torch.cat(processed_imgs, dim=0).unsqueeze(0).to(device)

# -------------------------- 帧率计数器 --------------------------
class FPSCounter:
    def __init__(self):
        self.frame_times = []
        self.fps = 0.0
        self.last_console_print = 0.0
        self.last_frame_timestamp = 0 
    
    def update(self):
        current_time = time.time()
        self.frame_times.append(current_time)
        self.frame_times = [t for t in self.frame_times if current_time - t < 1.0]
        if len(self.frame_times) > 1:
            self.fps = len(self.frame_times) / (self.frame_times[-1] - self.frame_times[0])
    
    def get_fps(self): 
        return round(self.fps, 1)
    
    def print_fps_to_console(self, interval):
        if time.time() - self.last_console_print >= interval:
            print(f"\r实时推理速度：{self.get_fps()} FPS (模型限制)", end="", flush=True)
            self.last_console_print = time.time()
    
    def is_new_frame(self, current_timestamp):
        if current_timestamp != self.last_frame_timestamp:
            self.last_frame_timestamp = current_timestamp
            return True
        return False

# -------------------------- 共享内存结构 --------------------------
class ShmHeader(ctypes.Structure):
    _fields_ = [("width", ctypes.c_int), ("height", ctypes.c_int), ("fps", ctypes.c_double),
                ("timestamp", ctypes.c_uint64), ("is_valid", ctypes.c_bool)]
HEADER_SIZE = ctypes.sizeof(ShmHeader)
IMG_DATA_OFFSET = HEADER_SIZE

# -------------------------- 主函数 --------------------------
def main():
    if MODE not in ["show", "save_video"]:
        return
    
    print(f"=== 偏振去散射推理 | 模式：{MODE} | 已启用时间同步补帧 ===")
    shm_fd, shm_map, video_writer = -1, None, None
    window_name = "Polar Descattering Output"
    
    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = load_model(CHECKPOINT_PATH, device)
        shm_path = f"/dev/shm{SHARED_MEM_NAME}"
        
        if not os.path.exists(shm_path): raise Exception("共享内存不存在！")
        shm_fd = os.open(shm_path, os.O_RDONLY)
        shm_map = mmap.mmap(shm_fd, SHARED_MEM_SIZE, mmap.MAP_SHARED, mmap.PROT_READ)
        
        # 获取目标视频流帧率（例如30FPS）
        current_header = ShmHeader.from_buffer_copy(shm_map[:HEADER_SIZE])
        TARGET_FPS = current_header.fps if (0 < current_header.fps <= 60) else 30.0
        FRAME_INTERVAL = 1.0 / TARGET_FPS
        
        if MODE == "save_video":
            fourcc = cv2.VideoWriter_fourcc(*"XVID")
            video_writer = cv2.VideoWriter(VIDEO_SAVE_PATH, fourcc, TARGET_FPS, (IMG_WIDTH, IMG_HEIGHT))
            print(f"✅ 录制启动：目标 {TARGET_FPS} FPS")

        infer_fps_counter = FPSCounter()
        frame_count = 0
        video_time_cursor = 0.0  # 视频内部时间指针
        start_time = None        # 录制起始真实时间

        print("✅ 开始推理...（按ESC退出）")
        with torch.no_grad():
            while True:
                current_header = ShmHeader.from_buffer_copy(shm_map[:HEADER_SIZE])
                if not current_header.is_valid:
                    continue
                if not infer_fps_counter.is_new_frame(current_header.timestamp):
                    continue

                # --- 1. 推理过程 ---
                latest_img_data = shm_map[IMG_DATA_OFFSET:]
                polar_imgs = []
                for i in range(NUM_POLAR_IMGS):
                    s, e = i*SINGLE_IMG_SIZE, (i+1)*SINGLE_IMG_SIZE
                    img = np.frombuffer(latest_img_data[s:e], dtype=np.uint8).reshape(IMG_HEIGHT, IMG_WIDTH, 3)
                    polar_imgs.append(img)

                model_input = preprocess_polar_imgs(polar_imgs, transform, device)
                model_output = model(model_input)
                output_img_rgb = post_process_output(model_output[0], IMG_HEIGHT, IMG_WIDTH)
                
                infer_fps_counter.update()
                infer_fps_counter.print_fps_to_console(CONSOLE_FPS_INTERVAL)

                # --- 2. 图像渲染 ---
                output_img_bgr = cv2.cvtColor(output_img_rgb, cv2.COLOR_RGB2BGR)
                fps_text = f"FPS: {infer_fps_counter.get_fps()}"
                cv2.putText(output_img_bgr, fps_text, FPS_TEXT_POS, FPS_FONT, FPS_FONT_SIZE, FPS_FONT_SHADOW, FPS_FONT_THICK+2)
                cv2.putText(output_img_bgr, fps_text, FPS_TEXT_POS, FPS_FONT, FPS_FONT_SIZE, FPS_FONT_COLOR, FPS_FONT_THICK)

                # --- 3. 核心：时间同步与补帧逻辑 ---
                current_real_time = time.time()
                if start_time is None:
                    start_time = current_real_time
                
                total_elapsed_real_time = current_real_time - start_time

                if MODE == "show":
                    cv2.imshow(window_name, output_img_bgr)
                    if cv2.waitKey(1) & 0xFF == 27: break
                else:
                    # 如果当前视频进度落后于现实时间，则重复写入当前帧
                    # 比如推理用了0.25秒(4FPS)，而视频要求每0.033秒一帧，这里就会循环写入约7次
                    while video_time_cursor < total_elapsed_real_time:
                        video_writer.write(output_img_bgr)
                        frame_count += 1
                        video_time_cursor += FRAME_INTERVAL

    except Exception as e:
        print(f"\n❌ 错误：{str(e)}")
    finally:
        if shm_map: shm_map.close()
        if shm_fd >= 0: os.close(shm_fd)
        if video_writer:
            video_writer.release()
            print(f"\n✅ 视频保存完成！总帧数：{frame_count}，时长：{video_time_cursor:.2f}s")
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
