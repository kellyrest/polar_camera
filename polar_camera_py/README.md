# polar_camera_py — 水下偏振去散射算法与实时推理模块

本目录包含基于多分支 Transformer 的水下偏振去散射模型实现（参考论文 *Transformer-based underwater polarization descattering in natural illumination*, Ding et al., 2025），以及面向 **Jetson Orin Nano（JetPack 6.2 / TensorRT 10.3.0）** 的 ONNX/TensorRT 加速部署、共享内存实时推理与多相机采集脚本。

---

## 1. 环境依赖

```bash
pip install -r requirements.txt
```

- **基础训练/离线推理**：`torch`、`torchvision`、`numpy`、`opencv-python`、`pillow`、`tqdm`、`matplotlib`、`lpips`、`scikit-image`、`scikit-learn`、`tensorboard`
- **TensorRT 实时加速**（可选，边缘端推荐）：`tensorrt`（10.3.0）、`pycuda`
- **大恒相机直采**（仅 `dahengsave.py`）：`gxipy`
- **海康相机同步**（仅 `hik_mix*.py`）：海康 MVS SDK 运行库 + 本目录内置的 `MvImport/`

---

## 2. 模块与脚本清单

| 类别 | 文件 | 功能说明 |
| :--- | :--- | :--- |
| **网络与数据** | `models/transformer_net.py` | `PolarDescatteringNet`（BSConv + Super Token Attention + Dual Adaptive Neural Block + Selective Kernel Fusion） |
| | `data/dataset.py` | `PolarizationDataset`，读取 `0/45/90/135/GT` 5 个子目录并拼接为 12 通道输入张量 |
| **训练与评测** | `train.py` | 端到端训练（L1 Loss + LPIPS 感知损失，记录 MSE/PSNR/SSIM/LPIPS/Entropy/MI 与 TensorBoard） |
| | `inference.py` | 基于 PyTorch 权重的离线批量推理 |
| | `metrics.py` / `ssim.py` / `lipips.py` | 图像质量评测指标实现与目录批量评估脚本 |
| | `generate_s0_from_gt.py` | 使用 0° 和 90° 真值合成总光强图像 S0 |
| **TensorRT 加速** | `build_trt_opt.py` | 将 ONNX 构建为静态形状 FP16 TensorRT Engine（适配 Orin Nano 4GB 显存） |
| | `trt_inferer.py` | `TensorRTInferer` 通用推理封装与不可用异常定义 |
| **共享内存实时端** | `infer_by_tensorRT.py` / `test.py` | 读取 `/polarization_shm`，执行 TensorRT 实时去散射与显示/录屏 |
| | `polar_earl_time_infer.py` | 读取 `/polarization_shm`，执行 PyTorch 实时去散射 |
| | `so_aop_dolp.py` | 实时计算并可视化 S0、AoP、DoLP（支持 `--mode real/gray`） |
| | `save.py` | 共享内存图像与视频保存工具（支持 `--mode real/gray`） |
| **多相机应用** | `hik_mix_trt.py` | 海康 GigE 相机 + 偏振共享内存时间戳同步融合（TensorRT 优先，支持 PyTorch 降级） |
| | `hik_mix.py` / `hik_mix2.py` | 海康 + 偏振共享内存同步融合（PyTorch 版） |
| | `dahengsave.py` | 大恒相机 `gxipy` 直接采图 + TensorRT 推理保存（支持 `--mode real/gray`） |
| **辅助工具** | `clear.py` | 清理残留采集进程与共享内存资源 |

---

## 3. 数据集组织格式

`data/dataset.py` 要求训练集和验证集均按偏振角度与真值分目录组织（PNG 格式），支持带角度后缀命名（如 `scene1_0.png` 或 `scene1-0.png`）或直接与 `GT/` 同名：

```text
dataset/
├── train/
│   ├── 0/       # 0° 偏振图
│   ├── 45/      # 45° 偏振图
│   ├── 90/      # 90° 偏振图
│   ├── 135/     # 135° 偏振图
│   └── GT/      # 清晰真值图
└── valid/
    ├── 0/
    ├── 45/
    ├── 90/
    ├── 135/
    └── GT/
```

---

## 4. 常用命令

### 训练

```bash
python train.py \
    --train_dir /path/to/dataset/train \
    --val_dir /path/to/dataset/valid \
    --checkpoint_dir checkpoints \
    --log_dir logs \
    --batch_size 8 \
    --epochs 100 \
    --lr 2e-4 \
    --min_lr 1e-6 \
    --weight_decay 0.01 \
    --lambda_perceptual 0.1 \
    --save_interval 10
```

训练完成后权重会保存至 `checkpoints/best_model.pth` 与 `checkpoints/checkpoint_epoch_*.pth`。

### 离线批量推理

```bash
python inference.py \
    --checkpoint_path ./checkpoints/checkpoint_epoch_100.pth \
    --data_root /path/to/dataset/valid \
    --output_dir ./output \
    --batch_size 1 \
    --image_size 256
```

### 构建 TensorRT Engine

仓库已内置 `optimized_model/polar_orin_nano_256.onnx`，在目标 GPU / Jetson 设备上构建 `.engine`：

```bash
python build_trt_opt.py \
    --onnx_path ./optimized_model/polar_orin_nano_256.onnx \
    --engine_path ./optimized_model/polar_orin_nano_256.engine \
    --image_size 256 \
    --max_workspace 0.25
```

### 实时推理与采集

```bash
# 1. TensorRT 共享内存实时推理（需先启动 ../polar_camera_work 中的 C++ 采集端）
python infer_by_tensorRT.py

# 2. 偏振参量（S0 / AoP / DoLP）实时显示
python so_aop_dolp.py --mode real   # 或 --mode gray

# 3. 海康 + 偏振双源同步推理（TensorRT）
python hik_mix_trt.py

# 4. 大恒 Python 直采 + TensorRT 推理保存
python dahengsave.py --mode real    # 或 --mode gray
```

---

## 5. 模型架构概览

`PolarDescatteringNet`（`models/transformer_net.py`）采用编码器-解码器结构，输入为 4 个偏振角度 RGB 图像沿通道拼接形成的 **12 通道张量**（默认 `256×256`），输出 **3 通道去散射 RGB 图像**：

1. **Encoder-Decoder 主干**：`3×3` 初始特征提取 + 多层 Multi-Branch Transformer Blocks（MBTB）+ 下采样/上采样与跳跃连接。
2. **Multi-Branch Transformer Block（MBTB）**：
   - 分支 1：Super Token Attention（STA，迭代超令牌注意力）
   - 分支 2：Dual Adaptive Neural Block（DANB，结合 BSConv 蓝图可分离卷积）
   - 分支 3：残差直连
   - 融合层：Selective Kernel Fusion 自适应融合多分支特征
3. **损失函数**：`L1 Loss + λ · LPIPS Perceptual Loss`（默认 `λ = 0.1`）。

---

## 6. 引用

```bibtex
@article{ding2025transformer,
  title={Transformer-based underwater polarization descattering in natural illumination},
  author={Ding, et al.},
  journal={arXiv preprint},
  year={2025}
}
```
