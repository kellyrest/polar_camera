import torch
import torch.nn.functional as F
import numpy as np
from skimage.metrics import structural_similarity as ssim_fn
from skimage.measure import shannon_entropy
from sklearn.metrics import mutual_info_score
import lpips

def mse_metric(pred, target):
    """Mean Squared Error"""
    return F.mse_loss(pred, target).item()

def psnr_metric(pred, target, max_val=1.0):
    """Peak Signal-to-Noise Ratio"""
    mse = F.mse_loss(pred, target).item()
    if mse == 0:
        return float('inf')
    return 20 * np.log10(max_val) - 10 * np.log10(mse)

def ssim_metric(pred, target):
    """Structural Similarity Index (SSIM)"""
    # 转为numpy，HWC，范围0-1
    pred_np = pred.detach().cpu().numpy().transpose(1,2,0)
    target_np = target.detach().cpu().numpy().transpose(1,2,0)
    return ssim_fn(pred_np, target_np, data_range=1.0, channel_axis=2)

def lpips_metric(pred, target, lpips_fn):
    """LPIPS perceptual loss (lower is better, but可作为距离指标)"""
    # 输入需为[N,3,H,W]且范围[-1,1]
    pred = (pred * 2 - 1).unsqueeze(0)
    target = (target * 2 - 1).unsqueeze(0)
    return lpips_fn(pred, target).item()

def entropy_metric(img):
    """Shannon Entropy"""
    # img: [C,H,W]，转灰度
    img_gray = img.mean(dim=0).detach().cpu().numpy()
    return shannon_entropy(img_gray)

def mutual_info_metric(img1, img2, bins=256):
    """Mutual Information between two images"""
    # img1, img2: [C,H,W]，转灰度
    arr1 = img1.mean(dim=0).detach().cpu().numpy().flatten()
    arr2 = img2.mean(dim=0).detach().cpu().numpy().flatten()
    arr1 = np.digitize(arr1, np.linspace(0, 1, bins))
    arr2 = np.digitize(arr2, np.linspace(0, 1, bins))
    return mutual_info_score(arr1, arr2) 