import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import argparse
from models.transformer_net import PolarDescatteringNet
from data.dataset import PolarizationDataset, get_transforms
import lpips
import numpy as np
from metrics import mse_metric, psnr_metric, ssim_metric, lpips_metric, entropy_metric, mutual_info_metric
import time
from torchvision.utils import save_image

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

def denormalize(tensor, mean, std):
    mean = torch.tensor(mean, device=tensor.device).view(-1, 1, 1)
    std = torch.tensor(std, device=tensor.device).view(-1, 1, 1)
    return (tensor * std + mean).clamp(0, 1)

def train(args):
    # Set device
    device = torch.device('cuda:1' if torch.cuda.is_available() else 'cpu')
    
    # Create model
    model = PolarDescatteringNet(
        in_channels=12,  # 4 angles * 3 channels
        out_channels=3,
        dim=64,
        depth=4,
        num_heads=8
    ).to(device)
    
    # Loss functions
    l1_loss = nn.L1Loss()
    lpips_loss = lpips.LPIPS(net='alex').to(device)
    lpips_fn = lpips.LPIPS(net='alex').to(device)  # For metrics
    
    # Optimizer and scheduler
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, 
        T_max=args.epochs,
        eta_min=args.min_lr
    )
    
    # Data transforms
    train_transform, val_transform = get_transforms()
    
    # Datasets
    train_dataset = PolarizationDataset(args.train_dir, transform=None)
    val_dataset = PolarizationDataset(args.val_dir, transform=None)
    
    # Data loaders
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)
    
    # Tensorboard
    writer = SummaryWriter(args.log_dir)

    # === 新增：创建时间戳保存目录 ===
    timestamp = time.strftime('%Y%m%d_%H%M%S')
    result_root = os.path.join(args.checkpoint_dir, timestamp)
    train_result_dir = os.path.join(result_root, 'train_results')
    val_result_dir = os.path.join(result_root, 'val_results')
    ensure_dir(train_result_dir)
    ensure_dir(val_result_dir)
    train_metrics_txt = os.path.join(train_result_dir, 'metrics.txt')
    val_metrics_txt = os.path.join(val_result_dir, 'metrics.txt')
    train_best_psnr = {}
    val_best_psnr = {}

    # Training loop
    best_val_loss = float('inf')
    for epoch in range(args.epochs):
        # Training
        model.train()
        train_loss = 0
        mse_list, psnr_list, ssim_list, lpips_list, entropy_list, mi_list = [], [], [], [], [], []
        train_pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{args.epochs} [Train]')
        
        for batch_idx, batch in enumerate(train_pbar):
            inputs, targets, bases = batch
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            outputs = outputs.clamp(0, 1)  # 保证输出范围与S0一致
            l1 = l1_loss(outputs, targets)
            perceptual = lpips_loss(outputs, targets).mean()
            loss = l1 + args.lambda_perceptual * perceptual
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            # 逐样本计算指标和保存可视化
            for i in range(outputs.shape[0]):
                pred = outputs[i].clamp(0, 1)
                gt = targets[i].clamp(0, 1)
                base = bases[i]
                mse = mse_metric(pred, gt)
                psnr = psnr_metric(pred, gt)
                ssim = ssim_metric(pred, gt)
                lpips_val = lpips_metric(pred, gt, lpips_fn)
                entropy = entropy_metric(pred)
                mi = mutual_info_metric(pred, gt)
                mse_list.append(mse)
                psnr_list.append(psnr)
                ssim_list.append(ssim)
                lpips_list.append(lpips_val)
                entropy_list.append(entropy)
                mi_list.append(mi)
                # 保存PSNR最高的结果
                if (base not in train_best_psnr) or (psnr > train_best_psnr[base]['psnr']):
                    pred_vis = pred.clamp(0, 1)
                    gt_vis = gt.clamp(0, 1)
                    comp = torch.cat([pred_vis, gt_vis], dim=2)
                    save_path = os.path.join(train_result_dir, f'{base}_PSNR{psnr:.2f}.png')
                    save_image(comp, save_path)
                    train_best_psnr[base] = {
                        'psnr': psnr,
                        'mse': mse,
                        'ssim': ssim,
                        'lpips': lpips_val,
                        'entropy': entropy,
                        'mi': mi,
                        'img_path': save_path
                    }
            # 进度条展示主要指标
            train_pbar.set_postfix({
                'loss': loss.item(),
                'MSE': np.mean(mse_list),
                'PSNR': np.mean(psnr_list),
                'SSIM': np.mean(ssim_list),
                'lr': scheduler.get_last_lr()[0]
            })
        avg_train_loss = train_loss / len(train_loader)
        writer.add_scalar('Loss/train', avg_train_loss, epoch)
        writer.add_scalar('Train/MSE', np.mean(mse_list), epoch)
        writer.add_scalar('Train/PSNR', np.mean(psnr_list), epoch)
        writer.add_scalar('Train/SSIM', np.mean(ssim_list), epoch)
        writer.add_scalar('Train/LPIPS', np.mean(lpips_list), epoch)
        writer.add_scalar('Train/Entropy', np.mean(entropy_list), epoch)
        writer.add_scalar('Train/MI', np.mean(mi_list), epoch)
        writer.add_scalar('LR', scheduler.get_last_lr()[0], epoch)
        print(f'[Train Metrics] MSE: {np.mean(mse_list):.4f} | PSNR: {np.mean(psnr_list):.2f} | SSIM: {np.mean(ssim_list):.4f} | LPIPS: {np.mean(lpips_list):.4f} | Entropy: {np.mean(entropy_list):.4f} | MI: {np.mean(mi_list):.4f}')
        # 保存训练集指标txt
        with open(train_metrics_txt, 'w') as f:
            for k, v in train_best_psnr.items():
                f.write(f'{k},{v["psnr"]:.4f},{v["mse"]:.6f},{v["ssim"]:.4f},{v["lpips"]:.4f},{v["entropy"]:.4f},{v["mi"]:.4f},{v["img_path"]}\n')
        
        # Validation
        model.eval()
        val_loss = 0
        mse_list, psnr_list, ssim_list, lpips_list, entropy_list, mi_list = [], [], [], [], [], []
        val_pbar = tqdm(val_loader, desc=f'Epoch {epoch+1}/{args.epochs} [Val]')
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(val_pbar):
                inputs, targets, bases = batch
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
                outputs = outputs.clamp(0, 1)  # 保证输出范围与S0一致
                
                l1 = l1_loss(outputs, targets)
                perceptual = lpips_loss(outputs, targets).mean()
                loss = l1 + args.lambda_perceptual * perceptual
                val_loss += loss.item()
                for i in range(outputs.shape[0]):
                    pred = outputs[i].clamp(0, 1)
                    gt = targets[i].clamp(0, 1)
                    base = bases[i]
                    mse = mse_metric(pred, gt)
                    psnr = psnr_metric(pred, gt)
                    ssim = ssim_metric(pred, gt)
                    lpips_val = lpips_metric(pred, gt, lpips_fn)
                    entropy = entropy_metric(pred)
                    mi = mutual_info_metric(pred, gt)
                    mse_list.append(mse)
                    psnr_list.append(psnr)
                    ssim_list.append(ssim)
                    lpips_list.append(lpips_val)
                    entropy_list.append(entropy)
                    mi_list.append(mi)
                    # 保存PSNR最高的结果
                    if (base not in val_best_psnr) or (psnr > val_best_psnr[base]['psnr']):
                        pred_vis = pred.clamp(0, 1)
                        gt_vis = gt.clamp(0, 1)
                        comp = torch.cat([pred_vis, gt_vis], dim=2)
                        save_path = os.path.join(val_result_dir, f'{base}_PSNR{psnr:.2f}.png')
                        save_image(comp, save_path)
                        val_best_psnr[base] = {
                            'psnr': psnr,
                            'mse': mse,
                            'ssim': ssim,
                            'lpips': lpips_val,
                            'entropy': entropy,
                            'mi': mi,
                            'img_path': save_path
                        }
                val_pbar.set_postfix({
                    'loss': loss.item(),
                    'l1': l1.item(),
                    'perceptual': perceptual.item()
                })
        avg_val_loss = val_loss / len(val_loader)
        writer.add_scalar('Loss/val', avg_val_loss, epoch)
        writer.add_scalar('Val/MSE', np.mean(mse_list), epoch)
        writer.add_scalar('Val/PSNR', np.mean(psnr_list), epoch)
        writer.add_scalar('Val/SSIM', np.mean(ssim_list), epoch)
        writer.add_scalar('Val/LPIPS', np.mean(lpips_list), epoch)
        writer.add_scalar('Val/Entropy', np.mean(entropy_list), epoch)
        writer.add_scalar('Val/MI', np.mean(mi_list), epoch)
        print(f'[Val Metrics] MSE: {np.mean(mse_list):.4f} | PSNR: {np.mean(psnr_list):.2f} | SSIM: {np.mean(ssim_list):.4f} | LPIPS: {np.mean(lpips_list):.4f} | Entropy: {np.mean(entropy_list):.4f} | MI: {np.mean(mi_list):.4f}')
        # 保存验证集指标txt
        with open(val_metrics_txt, 'w') as f:
            for k, v in val_best_psnr.items():
                f.write(f'{k},{v["psnr"]:.4f},{v["mse"]:.6f},{v["ssim"]:.4f},{v["lpips"]:.4f},{v["entropy"]:.4f},{v["mi"]:.4f},{v["img_path"]}\n')
        # Update learning rate
        scheduler.step()
        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'loss': best_val_loss,
            }, os.path.join(args.checkpoint_dir, 'best_model.pth'))
        # Save checkpoint
        if (epoch + 1) % args.save_interval == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'loss': avg_val_loss,
            }, os.path.join(args.checkpoint_dir, f'checkpoint_epoch_{epoch+1}.pth'))

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--train_dir', type=str, default='../../dataset/train_1/', help='Path to training data')
    parser.add_argument('--val_dir', type=str, default='../../dataset/valid_1/', help='Path to validation data')
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints', help='Path to save checkpoints')
    parser.add_argument('--log_dir', type=str, default='logs', help='Path to save tensorboard logs')
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size')
    parser.add_argument('--epochs', type=int, default=100, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=2e-4, help='Initial learning rate')
    parser.add_argument('--min_lr', type=float, default=1e-6, help='Minimum learning rate')
    parser.add_argument('--weight_decay', type=float, default=0.01, help='Weight decay')
    parser.add_argument('--lambda_perceptual', type=float, default=0.1, help='Weight for perceptual loss')
    parser.add_argument('--save_interval', type=int, default=10, help='Save interval in epochs')
    
    args = parser.parse_args()
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)
    train(args) 