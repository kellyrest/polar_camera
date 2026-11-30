import os
import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr

def compute_metrics(output_dir, gt_dir):
    output_files = sorted([f for f in os.listdir(output_dir) if f.endswith('.png')])
    gt_files = sorted([f for f in os.listdir(gt_dir) if f.endswith('.png')])
    assert len(output_files) == len(gt_files), "输出和GT数量不一致"
    ssim_list = []

    psnr_list = []
    for i, (out_name, gt_name) in enumerate(zip(output_files, gt_files)):
        out_path = os.path.join(output_dir, out_name)
        gt_path = os.path.join(gt_dir, gt_name)
        out_img = cv2.imread(out_path)
        gt_img = cv2.imread(gt_path)
        if out_img is None or gt_img is None:
            continue
        # 保证两张图像都为 512x512
        # gt_img = cv2.resize(gt_img, (256, 256), interpolation=cv2.INTER_LINEAR)
        ssim_val = ssim(out_img, gt_img, data_range=255, channel_axis=-1)
        psnr_val = psnr(gt_img, out_img, data_range=255)
        print('i = {}, psnr = {:.6f}  ssim = {:.6f}'.format(i+1, psnr_val, ssim_val))

        ssim_list.append(ssim_val)
        psnr_list.append(psnr_val)
    print(f"平均SSIM: {np.mean(ssim_list):.4f}")
    print(f"平均PSNR: {np.mean(psnr_list):.4f}")

if __name__ == "__main__":
    output_dir = "./output/"
    gt_dir = "../../dataset/valid_1/GT"
    compute_metrics(output_dir, gt_dir)
