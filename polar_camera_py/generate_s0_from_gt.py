import os
from PIL import Image
import torch
from torchvision.transforms import ToTensor, ToPILImage
from tqdm import tqdm

def compute_s0(gt_imgs):
    # S0 = (I0 + I90) / 2.0
    s0 = (gt_imgs[0] + gt_imgs[1]) / 2.0
    return s0

def main(gt_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    angles = ['0', '90']  # 只用0和90度
    # 获取所有样本名（去掉角度和扩展名）
    all_files = [f for f in os.listdir(gt_dir) if f.endswith('.png')]
    base_names = set('_'.join(f.split('_')[:-1]) for f in all_files)
    to_tensor = ToTensor()
    to_pil = ToPILImage()

    for base in tqdm(base_names, desc="Processing S0"):
        gt_imgs = []
        valid = True
        for a in angles:
            path = os.path.join(gt_dir, f"{base}_{a}.png")
            if not os.path.exists(path):
                print(f"Missing: {path}")
                valid = False
                break
            gt_imgs.append(to_tensor(Image.open(path).convert('RGB')))
        if not valid:
            continue
        s0 = compute_s0(gt_imgs)
        # 保存为PNG
        s0_img = to_pil(s0)
        s0_img.save(os.path.join(output_dir, f"{base}_S0.png"))

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--gt_dir', type=str, required=True, help='Path to GT folder')
    parser.add_argument('--output_dir', type=str, required=True, help='Path to save S0 images')
    args = parser.parse_args()
    main(args.gt_dir, args.output_dir) 