import os
import ctypes
import mmap
import cv2
import time
import numpy as np
import torch
import torchvision.transforms as transforms
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit
from traceback import print_exc  # 导入异常打印

# ==================== 核心配置 ====================
MODE = "show"  # show / save_video
SHARED_MEM_NAME = "/polarization_shm"
SHARED_MEM_SIZE = 640 * 480 * 4 * 1 + 128  # 4路偏振图 + 头信息
IMG_WIDTH = 640
IMG_HEIGHT = 480
NUM_POLAR_IMGS = 4
SINGLE_IMG_SIZE = IMG_WIDTH * IMG_HEIGHT
CHECKPOINT_PATH = "./checkpoints/checkpoint_epoch_100.pth"
INFER_IMAGE_SIZE = 256
VIDEO_SAVE_PATH = "./polar_descattering_result.avi"
FPS_FONT_SIZE = 1.2
FPS_FONT_THICK = 3
CONSOLE_FPS_INTERVAL = 0.1
TRT_ENGINE_PATH = "./optimized_model/polar_orin_nano_256.engine"
TRT_LOG_LEVEL = trt.Logger.INFO
BATCH_SIZE = 1

# ==================== 数据预处理 ====================
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((INFER_IMAGE_SIZE, INFER_IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])

def post_process_output(output_tensor, target_h, target_w):
    """兼容TensorRT输出的numpy数组"""
    if isinstance(output_tensor, np.ndarray):
        output_tensor = torch.from_numpy(output_tensor)
    output_tensor = torch.clamp(output_tensor.detach().cpu(), 0.0, 1.0)
    img_np = output_tensor.mul(255).byte().permute(1, 2, 0).numpy()
    img_np = cv2.resize(img_np, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    return cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

def preprocess_polar_imgs(polar_imgs, transform, device):
    """预处理4路偏振图"""
    if len(polar_imgs) != NUM_POLAR_IMGS:
        raise ValueError(f"需要{NUM_POLAR_IMGS}张偏振图，实际{len(polar_imgs)}张")
    processed_imgs = []
    for img in polar_imgs:
        if img.shape != (IMG_HEIGHT, IMG_WIDTH):
            img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))
        processed_imgs.append(transform(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)))
    return torch.cat(processed_imgs, dim=0).unsqueeze(0).to(device)

# ==================== 帧率统计 ====================
class FPSCounter:
    def __init__(self):
        self.frame_times = []
        self.fps = 0.0
        self.last_console_print = time.time()
    
    def update(self):
        current_time = time.time()
        self.frame_times.append(current_time)
        # 保留1秒内的帧
        self.frame_times = [t for t in self.frame_times if current_time - t < 1.0]
        if len(self.frame_times) > 1:
            self.fps = len(self.frame_times) / (current_time - self.frame_times[0])
        else:
            self.fps = 0.0
    
    def get_fps(self): 
        return round(self.fps, 1)
    
    def print_fps_to_console(self, interval):
        current_time = time.time()
        if current_time - self.last_console_print >= interval:
            print(f"\r实时推理帧率：{self.get_fps()} FPS", end="", flush=True)
            self.last_console_print = current_time

# ==================== TensorRT 推理核心 (TRT 10.x 专用) ====================
class TRTInferer:
    def __init__(self, engine_path):
        self.logger = trt.Logger(TRT_LOG_LEVEL)
        self.engine = self.load_trt_engine(engine_path)
        self.context = self.engine.create_execution_context()
        # 分配缓冲区
        self.inputs, self.outputs, self.bindings, self.stream = self.allocate_buffers()
        
    def load_trt_engine(self, engine_path):
        """加载引擎并校验"""
        if not os.path.exists(engine_path):
            raise FileNotFoundError(f"引擎文件不存在: {engine_path}")
        
        trt.init_libnvinfer_plugins(self.logger, "")
        with open(engine_path, "rb") as f, trt.Runtime(self.logger) as runtime:
            engine = runtime.deserialize_cuda_engine(f.read())
            if engine is None:
                raise RuntimeError("引擎反序列化失败")
        return engine

    def allocate_buffers(self):
        """✅ 完全兼容 TRT 10.x 的缓冲区分配"""
        inputs = []
        outputs = []
        bindings = []
        stream = cuda.Stream()

        # 自动获取张量数量 (TRT 10.x 使用 num_io_tensors)
        num_tensors = self.engine.num_io_tensors
        
        for binding_idx in range(num_tensors):
            # TRT 10.x 专用 API
            tensor_name = self.engine.get_tensor_name(binding_idx)
            dtype = self.engine.get_tensor_dtype(tensor_name)
            is_input = self.engine.get_tensor_mode(tensor_name) == trt.TensorIOMode.INPUT
            
            # 获取形状
            if is_input:
                # 输入张量: 获取 opt shape
                shape = self.engine.get_tensor_profile_shape(tensor_name, 0)[1]
            else:
                # 输出张量: 获取静态 shape
                shape = self.engine.get_tensor_shape(tensor_name)
                
            size = trt.volume(shape) * BATCH_SIZE
            dtype_np = trt.nptype(dtype)

            # 分配内存
            try:
                host_mem = cuda.pagelocked_empty(size, dtype_np)
                device_mem = cuda.mem_alloc(host_mem.nbytes)
            except MemoryError:
                raise MemoryError(f"GPU显存不足，无法分配缓冲区")

            # ✅ TRT 10.x 必需: 绑定张量地址
            self.context.set_tensor_address(tensor_name, int(device_mem))
            
            bindings.append(int(device_mem))
            
            # 存储张量信息
            tensor_info = {'name': tensor_name, 'host': host_mem, 'device': device_mem, 'shape': shape}
            if is_input:
                inputs.append(tensor_info)
            else:
                outputs.append(tensor_info)

        return inputs, outputs, bindings, stream

    def infer(self, input_tensor):
        """执行推理 (同步模式，稳定可靠)"""
        try:
            # 1. 输入数据准备
            input_np = input_tensor.contiguous().cpu().numpy().astype(np.float32)
            expected_size = trt.volume(self.inputs[0]['shape']) * BATCH_SIZE
            
            if input_np.size != expected_size:
                raise ValueError(f"输入尺寸不匹配! 期望{expected_size}, 实际{input_np.size}")
            
            # 2. 设置输入形状 (TRT 10.x 动态Shape必需)
            self.context.set_input_shape(self.inputs[0]['name'], self.inputs[0]['shape'])
            
            # 3. 数据拷贝
            np.copyto(self.inputs[0]["host"], input_np.ravel())
            cuda.memcpy_htod(self.inputs[0]["device"], self.inputs[0]["host"])
            print("mxshuchu",self.inputs[0]['shape'])
            # 4. 执行推理 (核心修复: 只传 bindings)
            success = self.context.execute_v2(self.bindings)
            
            if not success:
                raise RuntimeError("推理执行失败!")
            
            # 5. 输出拷贝
            outputs_np = []
            for output in self.outputs:
                cuda.memcpy_dtoh(output["host"], output["device"])
                outputs_np.append(output["host"].reshape(output["shape"]))
            
            return outputs_np[0]
        
        except Exception as e:
            raise RuntimeError(f"推理失败: {str(e)}")

# ==================== 共享内存头定义 ====================
class ShmHeader(ctypes.Structure):
    _fields_ = [("width", ctypes.c_int), ("height", ctypes.c_int), ("fps", ctypes.c_double),
                ("timestamp", ctypes.c_uint64), ("is_valid", ctypes.c_bool)]
HEADER_SIZE = ctypes.sizeof(ShmHeader)
IMG_DATA_OFFSET = HEADER_SIZE

# ==================== 主函数 ====================
def main():
    print(f"=== 偏振去散射推理 (TensorRT加速) | 模式：{MODE} ===")
    shm_fd = -1
    shm_map = None
    video_writer = None
    trt_inferer = None
    window_name = "Polar Descattering (TRT)"
    
    try:
        # 初始化TensorRT
        if not os.path.exists(TRT_ENGINE_PATH):
            raise FileNotFoundError(f"TRT引擎不存在: {TRT_ENGINE_PATH}")
        
        trt_inferer = TRTInferer(TRT_ENGINE_PATH)
        # ✅ 修复: 使用 num_io_tensors (不再使用 num_bindings)
        print(f"✅ TensorRT引擎加载成功! 张量数量: {trt_inferer.engine.num_io_tensors}")

        # 初始化共享内存
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        shm_path = f"/dev/shm{SHARED_MEM_NAME}"
        
        if not os.path.exists(shm_path):
            raise FileNotFoundError(f"共享内存不存在: {shm_path}")
        
        shm_fd = os.open(shm_path, os.O_RDONLY)
        shm_map = mmap.mmap(shm_fd, SHARED_MEM_SIZE, mmap.MAP_SHARED, mmap.PROT_READ)
        infer_fps_counter = FPSCounter()

        # 初始化显示/保存
        if MODE == "show":
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(window_name, IMG_WIDTH, IMG_HEIGHT)
        else:
            fourcc = cv2.VideoWriter_fourcc(*"XVID")
            video_writer = cv2.VideoWriter(VIDEO_SAVE_PATH, fourcc, 30, (IMG_WIDTH, IMG_HEIGHT))
            if not video_writer.isOpened():
                raise RuntimeError("视频写入器初始化失败")

        # 推理循环
        print("✅ 开始推理 (按ESC退出)...")
        with torch.no_grad():
            while True:
                # 读取共享内存头
                try:
                    current_header = ShmHeader.from_buffer_copy(shm_map[:HEADER_SIZE])
                    if not current_header.is_valid:
                        time.sleep(0.001)
                        continue
                except:
                    continue
                
                # 读取图像数据
                try:
                    latest_img_data = shm_map[IMG_DATA_OFFSET:]
                    if len(latest_img_data) < NUM_POLAR_IMGS * SINGLE_IMG_SIZE:
                        continue
                except:
                    continue
                
                # 解析偏振图
                polar_imgs = []
                for i in range(NUM_POLAR_IMGS):
                    s = i * SINGLE_IMG_SIZE
                    e = s + SINGLE_IMG_SIZE
                    img = np.frombuffer(latest_img_data[s:e], dtype=np.uint8).reshape(IMG_HEIGHT, IMG_WIDTH)
                    polar_imgs.append(img)
                
                # 推理流程
                model_input = preprocess_polar_imgs(polar_imgs, transform, device)
                print("mxshuru",model_input.shape)
                
                model_output = trt_inferer.infer(model_input)
                output_img = post_process_output(model_output, IMG_HEIGHT, IMG_WIDTH)
                
                # 帧率控制
                infer_fps_counter.update()
                infer_fps_counter.print_fps_to_console(CONSOLE_FPS_INTERVAL)

                # 绘制帧率
                fps_text = f"TRT FPS: {infer_fps_counter.get_fps()}"
                cv2.putText(output_img, fps_text, (15,40), cv2.FONT_HERSHEY_SIMPLEX, 
                            FPS_FONT_SIZE, (0,0,0), FPS_FONT_THICK+2)
                cv2.putText(output_img, fps_text, (15,40), cv2.FONT_HERSHEY_SIMPLEX, 
                            FPS_FONT_SIZE, (255,255,255), FPS_FONT_THICK)

                # 显示/保存
                if MODE == "show":
                    cv2.imshow(window_name, output_img)
                    if cv2.waitKey(1) & 0xFF == 27:
                        print("\n📤 收到退出指令")
                        break
                else:
                    video_writer.write(output_img)

    except KeyboardInterrupt:
        print("\n📤 用户手动中断")
    except Exception as e:
        print(f"\n❌ 程序异常: {e}")
        print_exc()  # 打印详细堆栈
    finally:
        # 强制释放所有资源
        print("\n📤 正在释放资源...")
        if shm_map:
            shm_map.close()
        if shm_fd >= 0:
            os.close(shm_fd)
        if video_writer:
            video_writer.release()
            print(f"✅ 视频已保存至: {VIDEO_SAVE_PATH}")
        if MODE == "show":
            cv2.destroyAllWindows()
        print("✅ 所有资源已释放，程序退出")

if __name__ == "__main__":
    main()
