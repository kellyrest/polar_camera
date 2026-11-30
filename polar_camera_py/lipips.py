import torch
import torchvision.transforms as transforms
import lpips
import cv2
import os 
import numpy as np
# ---------------- UIQM Evaluator Class ----------------
class LPIPSEvaluator:
    """
    LPIPS指标计算器，比较两张图像的感知距离。
    """
    def __init__(self, net_type='alex', use_gpu=False):
        self.model = lpips.LPIPS(net=net_type)
        if use_gpu and torch.cuda.is_available():
            self.model.cuda()
        self.use_gpu = use_gpu and torch.cuda.is_available()
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])

    def evaluate(self, img_path1, img_path2):
        img1 = cv2.imread(img_path1)
        img2 = cv2.imread(img_path2)
        if img1 is None or img2 is None:
            raise ValueError(f"无法读取图像: {img_path1} 或 {img_path2}")
        h, w = img2.shape[:2]  # 以gt图为基准
        img1 = cv2.resize(img1, (w, h), interpolation=cv2.INTER_LINEAR)
        img1 = cv2.cvtColor(img1, cv2.COLOR_BGR2RGB)
        img2 = cv2.cvtColor(img2, cv2.COLOR_BGR2RGB)
        img1_tensor = self.transform(img1).unsqueeze(0)
        img2_tensor = self.transform(img2).unsqueeze(0)
        if self.use_gpu:
            img1_tensor = img1_tensor.cuda()
            img2_tensor = img2_tensor.cuda()
        with torch.no_grad():
            lpips_score = self.model(img1_tensor, img2_tensor).item()
        return lpips_score

    def evaluate_folder(self, output_dir, gt_dir):
        output_files = sorted([f for f in os.listdir(output_dir) if f.endswith('.png')])
        gt_files = sorted([f for f in os.listdir(gt_dir) if f.endswith('.png')])
        assert len(output_files) == len(gt_files), "输出和GT数量不一致"
        lpips_list = []
        for i, (out_name, gt_name) in enumerate(zip(output_files, gt_files)):
            out_path = os.path.join(output_dir, out_name)
            gt_path = os.path.join(gt_dir, gt_name)
            score = self.evaluate(out_path, gt_path)
            print(f"i = {i+1}, LPIPS = {score:.6f}  name = {out_name}")
            lpips_list.append(score)
        print(f"平均LPIPS: {np.mean(lpips_list):.4f}")


if __name__ == "__main__":
    output_dir = "output"
    gt_dir = "../../dataset/valid_1/GT"
    # LPIPS批量评估
    lpips_evaluator = LPIPSEvaluator(net_type='alex', use_gpu=True)
    lpips_evaluator.evaluate_folder(output_dir, gt_dir)
