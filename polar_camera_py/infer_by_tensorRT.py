import os
import ctypes
import mmap
import cv2
import numpy as np
import torch
import torchvision.transforms as transforms
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit  # 自动初始化CUDA上下文
from models.transformer_net import PolarDescatteringNet

# -------------------------- 核心控制：窗口显示/保存视频 二选一 --------------------------
MODE = "show"  # show / save_video

# -------------------------- 共享内存/视频核心配置 --------------------------
SHARED_MEM_NAME = "/polarization_shm"
SHARED_MEM_SIZE = 640 * 480 * 4 * 1 + 128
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

# -------------------------- TensorRT 配置 --------------------------
TRT_ENGINE_PATH = "./optimized_model/polar_orin_nano.engine"  # TRT引擎保存路径
TRT_LOG_LEVEL = trt.Logger.INFO
BATCH_SIZE = 1

# -------------------------- 数据预处理/后处理（与原逻辑一致） --------------------------
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((INFER_IMAGE_SIZE, INFER_IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])

def post_process_output(output_tensor, target_h, target_w):
    output_tensor = torch.clamp(output_tensor.detach().cpu(), 0.0, 1.0)
    img_np = output_tensor.mul(255).byte().permute(1, 2, 0).numpy()
    img_np = cv2.resize(img_np, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    return cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

def preprocess_polar_imgs(polar_imgs, transform, device):
    processed_imgs = [transform(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)) for img in polar_imgs]
    return torch.cat(processed_imgs, dim=0).unsqueeze(0).to(device)

# -------------------------- 帧率计数器（不变） --------------------------
class FPSCounter:
    def __init__(self):
        self.frame_times = []
        self.fps = 0.0
        self.last_console_print = 0.0
    def update(self):
        current_time = time.time()
        self.frame_times.append(current_time)
        self.frame_times = [t for t in self.frame_times if current_time - t < 1.0]
        self.fps = len(self.frame_times)/(self.frame_times[-1]-self.frame_times[0]) if len(self.frame_times)>1 else 0.0
    def get_fps(self): return round(self.fps, 1)
    def print_fps_to_console(self, interval):
        if time.time() - self.last_console_print >= interval:
            print(f"\r实时推理帧率：{self.get_fps()} FPS", end="", flush=True)
            self.last_console_print = time.time()

# -------------------------- TensorRT 核心工具函数 --------------------------
class TRTInferer:
    def __init__(self, engine_path):
        self.logger = trt.Logger(TRT_LOG_LEVEL)
        self.engine = self.load_trt_engine(engine_path)
        self.context = self.engine.create_execution_context()
        self.inputs, self.outputs, self.bindings = self.allocate_buffers()

    def load_trt_engine(self, engine_path):
        """加载预生成的TensorRT引擎"""
        if not os.path.exists(engine_path):
            raise FileNotFoundError(f"TRT引擎文件不存在：{engine_path}，请先生成引擎！")
        with open(engine_path, "rb") as f, trt.Runtime(self.logger) as runtime:
            return runtime.deserialize_cuda_engine(f.read())

    def allocate_buffers(self):
        """
        为 TensorRT 引擎分配 GPU/CPU 缓冲区（适配 TensorRT 10.x）
        """
        inputs = []
        outputs = []
        bindings = []
        stream = cuda.Stream()

        # TensorRT 10.x 专用：通过 binding 索引获取形状
        def get_binding_shape_trt10(engine, binding_idx):
            tensor_name = engine.get_tensor_name(binding_idx)
            if engine.get_tensor_mode(tensor_name) == trt.TensorIOMode.INPUT:
                # 输入张量：取 profile 0 的 opt 形状
                return engine.get_tensor_profile_shape(tensor_name, 0)[0]
            else:
                # 输出张量：直接取静态形状
                return engine.get_tensor_shape(tensor_name)

        # ✅ 关键修正：使用 self.engine（真正的 TensorRT 引擎）获取 num_io_tensors
        for binding_idx in range(self.engine.num_io_tensors):
            # 1. 获取张量形状
            shape = get_binding_shape_trt10(self.engine, binding_idx)
            size = trt.volume(shape)

            # 2. 获取张量数据类型
            tensor_name = self.engine.get_tensor_name(binding_idx)
            dtype = self.engine.get_tensor_dtype(tensor_name)
            dtype_np = trt.nptype(dtype)

            # 3. 分配 CPU/GPU 内存
            host_mem = cuda.pagelocked_empty(size, dtype_np)
            device_mem = cuda.mem_alloc(host_mem.nbytes)
            bindings.append(int(device_mem))

            # 4. 区分输入/输出
            if self.engine.get_tensor_mode(tensor_name) == trt.TensorIOMode.INPUT:
                inputs.append({'host': host_mem, 'device': device_mem})
            else:
                outputs.append({'host': host_mem, 'device': device_mem})

        return inputs, outputs, bindings, stream
    def infer(self, input_tensor):
        """执行TensorRT推理"""
        # 1. 将PyTorch张量转为numpy并复制到主机内存
        input_np = input_tensor.contiguous().cpu().numpy().astype(np.float32)
        np.copyto(self.inputs[0]["host"], input_np.ravel())

        # 2. 主机→设备内存拷贝
        cuda.memcpy_htod_async(self.inputs[0]["device"], self.inputs[0]["host"], self.stream)

        # 3. 执行推理
        self.context.execute_async_v2(
            bindings=self.bindings,
            stream_handle=self.stream.handle
        )

        # 4. 设备→主机内存拷贝
        cuda.memcpy_dtoh_async(self.outputs[0]["host"], self.outputs[0]["device"], self.stream)
        self.stream.synchronize()

        # 5. 转换为PyTorch张量
        output_shape = self.engine.get_binding_shape(1)
        output_tensor = torch.from_numpy(self.outputs[0]["host"].reshape(output_shape))
        return output_tensor

def build_trt_engine(checkpoint_path, engine_path, input_shape=(1, 12, 256, 256)):
    """从PyTorch模型构建TensorRT引擎（仅首次需要）"""
    logger = trt.Logger(TRT_LOG_LEVEL)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    config = builder.create_builder_config()

    # 设置最大工作空间（根据GPU调整）
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)  # 1GB
    if builder.platform_has_fast_fp16:
        config.set_flag(trt.BuilderFlag.FP16)  # 启用FP16加速（可选）

    # 定义输入
    input_tensor = network.add_input(
        name="input",
        dtype=trt.float32,
        shape=input_shape
    )

    # 加载PyTorch模型并转换为ONNX（中间步骤）
    onnx_path = "./checkpoints/polar_descattering.onnx"
    device = torch.device("cuda")
    model = PolarDescatteringNet(in_channels=12, out_channels=3, dim=64, depth=4, num_heads=8).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    # 导出ONNX
    dummy_input = torch.randn(input_shape).to(device)
    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes=None,
        opset_version=12
    )

    # 解析ONNX并构建引擎
    parser = trt.OnnxParser(network, logger)
    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            for error in range(parser.num_errors):
                print(parser.get_error(error))
            raise RuntimeError("ONNX解析失败")

    # 构建并保存引擎
    serialized_engine = builder.build_serialized_network(network, config)
    with open(engine_path, "wb") as f:
        f.write(serialized_engine)
    print(f"✅ TensorRT引擎已保存至：{engine_path}")
    os.remove(onnx_path)  # 删除临时ONNX文件

# -------------------------- 主函数（核心逻辑保留，替换推理引擎） --------------------------
def main():
    import time  # 补充导入（避免作用域问题）
    if MODE not in ["show", "save_video"]:
        print(f"❌ MODE只能是'show'/'save_video'")
        return
    print(f"=== 偏振去散射推理 (TensorRT加速) | 模式：{MODE} ===")
    shm_fd, shm_map, video_writer, trt_inferer = -1, None, None, None
    window_name = "Polar Descattering Output (TRT)"
    frame_ts_prev = time.time()

    try:
        # 1. 初始化TensorRT引擎（首次运行需先构建）
        if not os.path.exists(TRT_ENGINE_PATH):
            print(f"⚠️ TRT引擎不存在，正在从PyTorch模型构建...")
            build_trt_engine(CHECKPOINT_PATH, TRT_ENGINE_PATH)
        trt_inferer = TRTInferer(TRT_ENGINE_PATH)
        print(f"✅ TensorRT引擎加载成功")

        # 2. 共享内存初始化
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        shm_path = f"/dev/shm{SHARED_MEM_NAME}"
        if not os.path.exists(shm_path): raise Exception("共享内存不存在，先启动C++程序！")
        shm_fd = os.open(shm_path, os.O_RDONLY)
        shm_map = mmap.mmap(shm_fd, SHARED_MEM_SIZE, mmap.MAP_SHARED, mmap.PROT_READ)
        infer_fps_counter = FPSCounter()

        # 3. 动态获取真实采集帧率
        current_header = ShmHeader.from_buffer_copy(shm_map[:HEADER_SIZE])
        REAL_FPS = current_header.fps if current_header.fps > 0 else 30
        FRAME_INTERVAL = 1.0 / REAL_FPS
        print(f"✅ 获真实采集帧率：{REAL_FPS:.1f} FPS | 帧间隔：{FRAME_INTERVAL:.4f}s")

        # 4. 窗口/视频初始化
        if MODE == "show":
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(window_name, IMG_WIDTH, IMG_HEIGHT)
        else:
            fourcc = cv2.VideoWriter_fourcc(*"XVID")
            video_writer = cv2.VideoWriter(VIDEO_SAVE_PATH, fourcc, REAL_FPS, (IMG_WIDTH, IMG_HEIGHT))
            if not video_writer.isOpened(): raise Exception("视频写入器初始化失败！")
            print(f"✅ 视频写入器启动 | 保存路径：{VIDEO_SAVE_PATH} | 播放帧率：{REAL_FPS:.1f}")

        # 5. 核心推理循环（替换为TensorRT推理）
        print("✅ 开始TensorRT加速推理...")
        with torch.no_grad():
            while True:
                # 读取共享内存数据
                current_header = ShmHeader.from_buffer_copy(shm_map[:HEADER_SIZE])
                if not current_header.is_valid: continue
                latest_img_data = shm_map[IMG_DATA_OFFSET:]

                # 解析4路偏振图
                polar_imgs = []
                for i in range(NUM_POLAR_IMGS):
                    s, e = i*SINGLE_IMG_SIZE, (i+1)*SINGLE_IMG_SIZE
                    img = np.frombuffer(latest_img_data[s:e], dtype=np.uint8).reshape(IMG_HEIGHT, IMG_WIDTH)
                    polar_imgs.append(img)

                # 预处理（与原逻辑一致）
                model_input = preprocess_polar_imgs(polar_imgs, transform, device)
                
                # TensorRT推理（替换原PyTorch推理）
                model_output = trt_inferer.infer(model_input)
                
                # 后处理+帧率更新
                output_img = post_process_output(model_output[0], IMG_HEIGHT, IMG_WIDTH)
                infer_fps_counter.update()
                infer_fps_counter.print_fps_to_console(CONSOLE_FPS_INTERVAL)

                # 添加帧率文字
                fps_text = f"TRT FPS: {infer_fps_counter.get_fps()}"
                cv2.putText(output_img, fps_text, (15,40), cv2.FONT_HERSHEY_SIMPLEX, FPS_FONT_SIZE, (0,0,0), FPS_FONT_THICK+2)
                cv2.putText(output_img, fps_text, (15,40), cv2.FONT_HERSHEY_SIMPLEX, FPS_FONT_SIZE, (255,255,255), FPS_FONT_THICK)

                # 帧间隔控制（保证帧率同步）
                frame_ts_curr = time.time()
                frame_delay = FRAME_INTERVAL - (frame_ts_curr - frame_ts_prev)
                if frame_delay > 0: time.sleep(frame_delay)
                frame_ts_prev = time.time()

                # 窗口显示/视频写入
                if MODE == "show":
                    cv2.imshow(window_name, output_img)
                    if cv2.waitKey(1) & 0xFF == 27:
                        print("\n📤 收到退出指令...")
                        break
                else:
                    video_writer.write(output_img)

    except Exception as e:
        print(f"\n\n❌ 程序异常：{str(e)}")
        import traceback
        traceback.print_exc()
    finally:
        # 资源释放
        if shm_map: shm_map.close()
        if shm_fd >=0: os.close(shm_fd)
        if video_writer:
            video_writer.release()
            print(f"\n✅ AVI视频保存完成：{VIDEO_SAVE_PATH} | 实际帧率：{REAL_FPS:.1f} FPS")
        if MODE == "show": cv2.destroyAllWindows()
        print("✅ 资源释放完成！")

# -------------------------- 共享内存头结构体（不变） --------------------------
class ShmHeader(ctypes.Structure):
    _fields_ = [("width", ctypes.c_int), ("height", ctypes.c_int), ("fps", ctypes.c_double),
                ("timestamp", ctypes.c_uint64), ("is_valid", ctypes.c_bool)]
HEADER_SIZE = ctypes.sizeof(ShmHeader)
IMG_DATA_OFFSET = HEADER_SIZE

if __name__ == "__main__":
    main()
