import os
import glob
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as transforms
from torchvision.transforms import ToTensor, Normalize, Resize, Compose
import cv2

class PolarizationDataset(Dataset):
    def __init__(self, root_dir, transform=None, target_transform=None, image_size=(256, 256)):
        self.root_dir = root_dir
        self.angles = ['0', '45', '90', '135']
        self.gt_dir = 'GT'
        self.all_dirs = self.angles + [self.gt_dir]
        self.image_size = image_size
        # 默认输入与真值变换
        self.transform = transform or transforms.Compose([
            transforms.Resize(self.image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        self.target_transform = target_transform or transforms.Compose([
            transforms.Resize(self.image_size),
            transforms.ToTensor()
        ])
        # 收集各目录下的图片路径
        self.img_dict = {d: {} for d in self.all_dirs}
        for d in self.all_dirs:
            dir_path = os.path.join(self.root_dir, d)
            if not os.path.isdir(dir_path):
                raise FileNotFoundError(f"Required directory '{d}' not found in {self.root_dir}")
            for fname in os.listdir(dir_path):
                if not fname.lower().endswith('.png'):
                    continue
                normalized = self._normalize_name(fname) if d in self.angles else fname
                self.img_dict[d][normalized] = os.path.join(dir_path, fname)
        # 交集确保每个样本都齐全
        name_sets = [set(self.img_dict[d].keys()) for d in self.all_dirs]
        common_names = set.intersection(*name_sets) if name_sets else set()
        if not common_names:
            raise ValueError(f"No complete polarization samples found in {self.root_dir}")
        self.samples = sorted(common_names)
        # 简单检查缺失样本，便于调试
        for d in self.all_dirs:
            missing = set(self.samples) - set(self.img_dict[d].keys())
            if missing:
                print(f"Warning: {d} missing {len(missing)} samples")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample_name = self.samples[idx]
        polar_tensors = []
        for angle in self.angles:
            img = Image.open(self.img_dict[angle][sample_name]).convert('RGB')
            tensor = self.transform(img) if self.transform else transforms.ToTensor()(img)
            polar_tensors.append(tensor)
        target_img = Image.open(self.img_dict[self.gt_dir][sample_name]).convert('RGB')
        target_tensor = self.target_transform(target_img) if self.target_transform else transforms.ToTensor()(target_img)
        input_tensor = torch.cat(polar_tensors, dim=0)  # [12, H, W]
        return input_tensor, target_tensor, sample_name

    def _normalize_name(self, filename):
        base, ext = os.path.splitext(filename)
        for angle in self.angles:
            for sep in ['_', '-']:
                suffix = f"{sep}{angle}"
                if base.endswith(suffix):
                    return f"{base[: -len(suffix)]}{ext}"
        return f"{base}{ext}"

def get_transforms():
    """Get data transforms for training and validation"""
    train_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])
    
    return train_transform, val_transform 