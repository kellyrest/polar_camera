# Transformer-based Underwater Polarization Descattering

This repository contains the implementation of the paper "Transformer-based underwater polarization descattering in natural illumination". The model uses a multi-branch transformer architecture to remove scattering effects from underwater polarized images.

## Requirements

Install the required packages:

```bash
pip install -r requirements.txt
```

## Project Structure

```
.
├── models/
│   └── transformer_net.py    # Network architecture
├── data/
│   └── dataset.py           # Data loading and preprocessing
├── train.py                 # Training script
├── inference.py            # Inference script
├── requirements.txt        # Project dependencies
└── README.md              # This file
```

## Data Organization

The dataset should be organized as follows:

```
dataset/
├── scene1/
│   ├── 0.png    # 0° polarization angle
│   ├── 45.png   # 45° polarization angle
│   ├── 90.png   # 90° polarization angle
│   ├── 135.png  # 135° polarization angle
│   └── gt.png   # Ground truth (optional)
├── scene2/
│   └── ...
└── ...
```

## Training

To train the model:

```bash
python train.py \
    --train_dir /path/to/train/data \
    --val_dir /path/to/val/data \
    --checkpoint_dir checkpoints \
    --log_dir logs \
    --batch_size 8 \
    --epochs 100 \
    --lr 1e-4 \
    --lambda_perceptual 0.1 \
    --save_interval 10
```

## Inference

To run inference on new images:

```bash
python inference.py \
    --checkpoint_path /path/to/checkpoint.pth \
    --input_dir /path/to/input/images \
    --output_dir /path/to/save/results
```

## Model Architecture

The model consists of:

1. **Encoder-Decoder Structure**
   - Encoder: 3×3 convolution + Multi-Branch Transformer Blocks (MBTB) + downsampling
   - Decoder: MBTB + upsampling + skip connections

2. **Multi-Branch Transformer Block (MBTB)**
   - Branch 1: Super Token Attention (STA)
   - Branch 2: Dual Adaptive Neural Block (DANB)
   - Branch 3: Residual connection
   - Selective Kernel Fusion for branch outputs

3. **Loss Functions**
   - L1 Loss
   - Perceptual Loss (LPIPS)

## Citation

If you use this code in your research, please cite:

```bibtex
@article{ding2025transformer,
  title={Transformer-based underwater polarization descattering in natural illumination},
  author={Ding, et al.},
  journal={arXiv preprint},
  year={2025}
}
```