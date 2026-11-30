# 水下偏振成像采集与实时去散射系统（Polar Camera）

面向 **Jetson Orin Nano / Linux ARM64** 边缘计算平台的水下偏振图像采集、跨进程共享内存传输与 **Transformer + TensorRT** 实时去散射系统。

本项目由 **C++ 偏振相机采集端（`polar_camera_work/`）** 与 **Python 算法训练、TensorRT 加速及多相机实时推理端（`polar_camera_py/`）** 两部分组成，算法核心实现参考论文 *Transformer-based underwater polarization descattering in natural illumination*（Ding et al., 2025）。

---

## 核心特性

- **多品牌相机支持**：
  - **Lucid 偏振相机**（Arena SDK C++ 实时采集、白平衡校正与 4 角度偏振解算）
  - **大恒（Daheng）偏振相机**（支持 C++ GxIAPI 共享内存模式与 Python `gxipy` 直采模式）
  - **海康（Hikvision）GigE 相机融合**（通过 `MvImport/` 与偏振流时间戳对齐，实现双视角同步采集与实时推理）
- **低延迟跨进程通信**：C++ 采集端与 Python 推理端通过 Linux POSIX 共享内存（`/polarization_shm`）零拷贝交互 4 路偏振图像（0° / 45° / 90° / 135°）。
- **轻量高效边缘推理**：基于多分支 Transformer 网络 `PolarDescatteringNet`（12 通道输入 → 3 通道去散射输出），内置 **TensorRT 10.3 FP16** 引擎构建与推理封装，支持在无 TensorRT 环境时自动降级至 PyTorch。
- **偏振物理量实时计算**：支持实时解算并可视化 **S0（总光强）、AoP（偏振角）、DoLP（线偏振度）**，并提供彩色（`real`）与灰度（`gray`）双模式。

---

## 系统架构

```mermaid
flowchart LR
    A["偏振相机<br/>(Lucid / Daheng)"] --> B["C++ 采集端<br/>polar_camera_work"]
    B -->|"4路偏振角 RGB (256x256)<br/>POSIX 共享内存 /polarization_shm"| C["Python 实时消费端<br/>polar_camera_py"]
    H["海康 GigE 相机<br/>(MvImport, 可选)"] -->|"时间戳同步"| C
    C --> D["TensorRT FP16 引擎<br/>(失败时自动降级 PyTorch)"]
    C --> E["偏振参量解算<br/>S0 / AoP / DoLP"]
    D --> F["实时窗口预览 / 视频与图像落盘"]
    E --> F
```

### 共享内存协议（`/polarization_shm`）

C++ 端与 Python 端严格对齐以下内存布局：

- **共享内存名称**：`/polarization_shm`
- **总大小**：`256 × 256 × 4 × 3 + 128` 字节（128 字节预留头部 + 4 路 `256×256` RGB 图像）
- **帧头结构（`ShmHeader`）**：

| 字段 | 类型 | 说明 |
| :--- | :--- | :--- |
| `width` | `int32` | 单路偏振子图宽度（默认 `256`） |
| `height` | `int32` | 单路偏振子图高度（默认 `256`） |
| `fps` | `double` | 采集端实时帧率 |
| `timestamp` | `uint64` | 帧时间戳（毫秒） |
| `is_valid` | `bool` | 当前帧数据是否有效 |

---

## 目录结构

```text
polar_camera/
├── README.md                                        # 项目总说明（本文件）
├── .gitignore                                       # Git 忽略规则（排除权重/引擎/编译产物等）
├── polar_camera_work/                               # C++ 偏振相机采集端
│   ├── CMakeLists.txt                               # CMake 构建配置（Lucid Arena SDK + OpenCV）
│   ├── compile.sh                                   # 一键编译脚本（Linux ARM64）
│   ├── Cpp_Polarization_Angles.cpp                  # Lucid 偏振相机采集与共享内存写入
│   └── complete_daheng_polarization_camera.cpp      # 大恒偏振相机 C++ 采集与共享内存写入
└── polar_camera_py/                                 # Python 训练、TensorRT 加速与实时应用端
    ├── README.md                                    # Python 模块详细文档
    ├── requirements.txt                             # Python 基础依赖
    ├── models/transformer_net.py                    # PolarDescatteringNet（MBTB / STA / DANB）
    ├── data/dataset.py                              # PolarizationDataset 数据加载器
    ├── train.py                                     # 模型训练脚本（L1 + LPIPS + TensorBoard）
    ├── inference.py                                 # 离线批量推理脚本
    ├── build_trt_opt.py                             # ONNX -> TensorRT 10.3 FP16 引擎构建脚本
    ├── trt_inferer.py                               # TensorRT / PyCUDA 通用推理封装
    ├── infer_by_tensorRT.py                         # 共享内存 + TensorRT 实时去散射
    ├── polar_earl_time_infer.py                     # 共享内存 + PyTorch 实时去散射
    ├── test.py                                      # 共享内存 + TensorRT 实时测试脚本
    ├── save.py                                      # 共享内存图像/视频采集保存工具
    ├── so_aop_dolp.py                               # S0 / AoP / DoLP 偏振参量实时可视化
    ├── hik_mix_trt.py                               # 海康 + 偏振共享内存多路同步（TensorRT 版）
    ├── hik_mix.py / hik_mix2.py                     # 海康 + 偏振共享内存多路同步（PyTorch 版）
    ├── dahengsave.py                                # 大恒 Python SDK 直采 + TensorRT 推理保存
    ├── MvImport/                                    # 海康相机 Python SDK 封装
    ├── metrics.py / ssim.py / lipips.py             # PSNR / SSIM / LPIPS / 熵 / 互信息评测
    ├── generate_s0_from_gt.py                       # 由 0° / 90° 真值生成 S0 图像工具
    ├── clear.py                                     # 进程与共享内存清理辅助脚本
    ├── optimized_model/polar_orin_nano_256.onnx     # 256×256 导出的 ONNX 模型
    └── output/                                      # 测试集去散射结果样例（10 张）
```

> **说明**：出于仓库体积与跨平台兼容考虑，本仓库未包含 `.pth` 训练权重、强绑定硬件架构的 `.engine` 文件及 C++ `build/` 目录。部署时可使用仓库内自带的 `polar_camera_py/optimized_model/polar_orin_nano_256.onnx` 直接在目标设备上构建 TensorRT 引擎，或自行训练/放置权重至 `polar_camera_py/checkpoints/`。

---

## 环境与部署步骤

### 1. 环境要求

- **目标边缘平台**：NVIDIA Jetson Orin Nano（JetPack 6.2 / Ubuntu ARM64 / TensorRT 10.3.0）
- **C++ 端依赖**：CMake ≥ 3.16、GCC/G++（C++11）、OpenCV 4、Lucid Arena SDK（ARM64）或大恒 GxIAPI SDK
- **Python 端依赖**：Python 3.8–3.10、PyTorch ≥ 1.9、OpenCV、TensorRT + PyCUDA（用于 TRT 加速）

安装 Python 基础依赖：

```bash
cd polar_camera_py
pip install -r requirements.txt
```

### 2. 编译并启动 C++ 采集端（Lucid 相机示例）

确保系统已安装 Arena SDK（默认路径 `$HOME/Desktop/camera/ArenaSDK_Linux_ARM64`，可按实际路径在 `compile.sh` 或 `CMakeLists.txt` 中修改）：

```bash
cd polar_camera_work
chmod +x compile.sh
./compile.sh

# 运行采集程序（写入 /polarization_shm）
cd build
sudo ./polarization_angles
```

### 3. 构建 TensorRT 推理引擎（目标设备本地执行）

使用仓库提供的 `polar_orin_nano_256.onnx` 在目标 Jetson 设备上构建 FP16 引擎：

```bash
cd polar_camera_py
python build_trt_opt.py \
    --onnx_path ./optimized_model/polar_orin_nano_256.onnx \
    --engine_path ./optimized_model/polar_orin_nano_256.engine \
    --image_size 256 \
    --max_workspace 0.25
```

### 4. 运行实时推理与偏振可视化

在 C++ 采集端启动后，按需运行对应的 Python 消费脚本：

```bash
cd polar_camera_py

# 方式 A：TensorRT 实时去散射（共享内存）
python infer_by_tensorRT.py

# 方式 B：实时计算并显示 S0 / AoP / DoLP（支持 --mode real 或 gray）
python so_aop_dolp.py --mode real

# 方式 C：海康 GigE 相机 + 偏振流同步融合（TensorRT 加速）
python hik_mix_trt.py

# 方式 D：大恒相机 Python 直采 + TensorRT 实时保存（无需启动 C++ 端）
python dahengsave.py --mode real
```

> **提示**：部分早期脚本（如 `hik_mix.py`、`hik_mix2.py`、`save.py`、`so_aop_dolp.py`）中保留了 Jetson 本机的绝对权重路径 `/home/nvidia/Desktop/...`，使用前请按本机路径修改 `CHECKPOINT_PATH`。

### 5. 模型训练与离线批量推理

数据集需按偏振角度分目录存放（详见 [polar_camera_py/README.md](polar_camera_py/README.md)）：

```text
dataset_split/
├── 0/     # 0° 偏振图像 (*.png)
├── 45/    # 45° 偏振图像 (*.png)
├── 90/    # 90° 偏振图像 (*.png)
├── 135/   # 135° 偏振图像 (*.png)
└── GT/    # 清晰真值图像 (*.png)
```

训练与离线推理示例：

```bash
cd polar_camera_py

# 训练模型
python train.py \
    --train_dir /path/to/train \
    --val_dir /path/to/val \
    --checkpoint_dir checkpoints \
    --log_dir logs \
    --batch_size 8 \
    --epochs 100 \
    --lr 2e-4 \
    --lambda_perceptual 0.1

# 离线批量推理
python inference.py \
    --checkpoint_path ./checkpoints/best_model.pth \
    --data_root /path/to/valid \
    --output_dir ./output \
    --image_size 256
```

---

## 测试效果预览

以下为模型在 45° / 60° 观测角、不同水体浊度条件下的部分去散射输出样例（位于 `polar_camera_py/output/`）：

| 45° · 浊度 1.00（色卡） | 45° · 浊度 1.76（珊瑚） | 45° · 浊度 2.52（木块） | 45° · 浊度 3.28（羽毛球） | 45° · 浊度 4.04（菠萝） |
| :---: | :---: | :---: | :---: | :---: |
| ![45-1.00_color_card](polar_camera_py/output/45-1.00_color_card.png) | ![45-1.76_coral](polar_camera_py/output/45-1.76_coral.png) | ![45-2.52_wood](polar_camera_py/output/45-2.52_wood.png) | ![45-3.28_badminton](polar_camera_py/output/45-3.28_badminton.png) | ![45-4.04_pineapple](polar_camera_py/output/45-4.04_pineapple.png) |

| 45° · 浊度 5.56（高浊度金属） | 60° · 浊度 1.00（鹿） | 60° · 浊度 1.76（瓷器） | 60° · 浊度 3.28（玻璃） | 60° · 浊度 4.04（茶叶） |
| :---: | :---: | :---: | :---: | :---: |
| ![45-5.56_gold](polar_camera_py/output/45-5.56_gold.png) | ![60-1.00_deer](polar_camera_py/output/60-1.00_deer.png) | ![60-1.76_china](polar_camera_py/output/60-1.76_china.png) | ![60-3.28_glass](polar_camera_py/output/60-3.28_glass.png) | ![60-4.04_tea](polar_camera_py/output/60-4.04_tea.png) |

---

## 参考文献

如在研究中使用了本仓库的去散射网络实现，请引用原论文：

```bibtex
@article{ding2025transformer,
  title={Transformer-based underwater polarization descattering in natural illumination},
  author={Ding, et al.},
  journal={arXiv preprint},
  year={2025}
}
```
