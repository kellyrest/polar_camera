import os
import argparse
import tensorrt as trt
import warnings

# 忽略无关警告
warnings.filterwarnings("ignore")

# TensorRT 10.3.0 标准日志配置（适配JetPack 6.2）
TRT_LOGGER = trt.Logger(trt.Logger.Severity.WARNING)
trt.init_libnvinfer_plugins(TRT_LOGGER, "")  # 初始化插件（10.3.0必需）

def get_onnx_input_info(network):
    """获取ONNX模型的输入信息（适配TensorRT 10.3.0）"""
    input_info = []
    for i in range(network.num_inputs):
        input_tensor = network.get_input(i)
        input_name = input_tensor.name
        input_shape = input_tensor.shape
        input_dtype = input_tensor.dtype
        input_info.append({
            "name": input_name,
            "shape": input_shape,
            "dtype": input_dtype,
            "index": i  # 新增索引，适配10.3.0
        })
    return input_info

def build_trt_engine_opt(args):
    # 1. 创建Builder、Network和Config（TensorRT 10.3.0 标准写法）
    builder = trt.Builder(TRT_LOGGER)
    # 关键：EXPLICIT_BATCH在10.3.0中必须显式指定
    network_flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(network_flags)
    builder_config = builder.create_builder_config()

    # ========== 核心：设置工作空间（TensorRT 10.3.0 单位为字节） ==========
    workspace_size_bytes = int(args.max_workspace * (1 << 30))
    builder_config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_size_bytes)

    # ========== 启用FP16（关闭INT8，避免校准报错） ==========
    if builder.platform_has_fast_fp16:
        builder_config.set_flag(trt.BuilderFlag.FP16)
        print(f"✅ 启用FP16加速（Orin Nano 4GB推荐）")
    else:
        warnings.warn("⚠️ 当前设备不支持FP16，将使用FP32，显存占用翻倍")

    # ========== 禁用冗余优化（10.3.0 显存优化） ==========
    builder_config.set_flag(trt.BuilderFlag.DISABLE_TIMING_CACHE)
    builder_config.set_flag(trt.BuilderFlag.REJECT_EMPTY_ALGORITHMS)
    builder_config.set_flag(trt.BuilderFlag.DIRECT_IO)

    # ========== 解析ONNX（TensorRT 10.3.0 兼容） ==========
    parser = trt.OnnxParser(network, TRT_LOGGER)
    if not os.path.exists(args.onnx_path):
        raise FileNotFoundError(f"ONNX文件不存在：{args.onnx_path}")
    
    with open(args.onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            error_msg = "ONNX解析失败：\n"
            for error in range(parser.num_errors):
                error_msg += f"  - {parser.get_error(error)}\n"
            raise RuntimeError(error_msg)

    # 打印ONNX输入信息
    input_info = get_onnx_input_info(network)
    print(f"\n📌 检测到ONNX模型输入信息 (TensorRT 10.3.0):")
    for idx, info in enumerate(input_info):
        print(f"   输入{idx+1} - 名称: {info['name']}, 形状: {info['shape']}, 类型: {info['dtype']}")

    # ========== 静态形状配置（TensorRT 10.3.0 核心修正） ==========
    for info in input_info:
        input_tensor = network.get_input(info["index"])
        input_shape = list(info["shape"])
        # 替换动态维度为指定尺寸
        for dim_idx in range(len(input_shape)):
            if input_shape[dim_idx] is None or input_shape[dim_idx] == -1:
                input_shape[dim_idx] = args.image_size
        input_tensor.shape = tuple(input_shape)
        print(f"🔧 为输入 {info['name']} 设置静态形状: {input_tensor.shape}")

    # ========== 构建引擎（TensorRT 10.3.0 标准API） ==========
    try:
        print(f"\n🚀 正在构建TensorRT 10.3.0引擎（Orin Nano 4GB优化版）...")
        serialized_engine = builder.build_serialized_network(network, builder_config)
        if serialized_engine is None:
            raise RuntimeError("引擎构建失败！原因：\n"
                              "1. ONNX模型不兼容TensorRT 10.3.0\n"
                              "2. 显存不足（尝试减小image_size至64）\n"
                              "3. 工作空间不足（尝试调大max_workspace至0.5）")
        
        # 反序列化引擎（仅为验证，不影响保存）
        runtime = trt.Runtime(TRT_LOGGER)
        engine = runtime.deserialize_cuda_engine(serialized_engine)
        if engine is None:
            raise RuntimeError("引擎反序列化失败（TensorRT 10.3.0）")
    except Exception as e:
        raise RuntimeError(f"TensorRT 10.3.0 构建失败：{str(e)}") from e

    # ========== 保存引擎文件（核心功能，无任何报错代码） ==========
    output_dir = os.path.dirname(args.engine_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
    
    with open(args.engine_path, "wb") as f:
        f.write(serialized_engine)
    # 仅保留最简成功提示，无任何统计代码
    print(f"\n✅ 引擎构建成功！(JetPack 6.2 + TensorRT 10.3.0)")
    print(f"   📁 引擎文件：{args.engine_path}")

    return engine

def main():
    parser = argparse.ArgumentParser(description="JetPack 6.2 + TensorRT 10.3.0 引擎构建（Orin Nano 4GB专属）")
    parser.add_argument("--onnx_path", required=True, help="ONNX文件路径（必填）")
    parser.add_argument("--engine_path", required=True, help="Engine输出路径（必填）")
    parser.add_argument("--image_size", type=int, default=256, help="输入尺寸（64/96，4GB显存推荐64）")
    parser.add_argument("--max_workspace", type=float, default=0.25, help="工作空间(GB)，4GB显存推荐0.25-0.5")
    args = parser.parse_args()

    # 执行引擎构建
    build_trt_engine_opt(args)

if __name__ == "__main__":
    main()