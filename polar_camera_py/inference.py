import os
import argparse
import torch
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
from tqdm import tqdm

from models.transformer_net import PolarDescatteringNet
from data.dataset import PolarizationDataset

def load_model(checkpoint_path, device):
    model = PolarDescatteringNet(
        in_channels=12,  # 4 angles * 3 channels
        out_channels=3,
        dim=64,
        depth=4,
        num_heads=8
    ).to(device)
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    return model

def run_inference(model, data_loader, device, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    def tensor_to_uint8_image(tensor):
        tensor = torch.clamp(tensor.detach().cpu(), 0.0, 1.0)
        np_img = tensor.mul(255).byte().permute(1, 2, 0).numpy()
        if np_img.shape[2] == 1:
            np_img = np_img[:, :, 0]
        return np_img

    with torch.no_grad():
        for inputs, _, names in tqdm(data_loader, desc='Running inference'):
            inputs = inputs.to(device)
            outputs = model(inputs).cpu()
            for output, sample_name in zip(outputs, names):
                out_img = tensor_to_uint8_image(output)
                save_name = f"{os.path.splitext(sample_name)[0]}.png"
                import cv2
                out_img = cv2.cvtColor(out_img, cv2.COLOR_RGB2BGR)
                cv2.imwrite(os.path.join(output_dir, save_name), out_img)

def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load model
    model = load_model(args.checkpoint_path, device)
    dataset = PolarizationDataset(
        root_dir=args.data_root,
        image_size=(args.image_size, args.image_size)
    )
    data_loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available()
    )

    run_inference(model, data_loader, device, args.output_dir)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint_path', type=str, default='./checkpoints/checkpoint_epoch_100.pth', help='Path to model checkpoint')
    parser.add_argument('--output_dir', type=str, default='./output/', help='Path to save output images')
    parser.add_argument('--data_root', type=str, default="../../dataset/valid_1/", help='Root directory containing 0/45/90/135/GT folders')
    parser.add_argument('--batch_size', type=int, default=1, help='Batch size for inference')
    parser.add_argument('--num_workers', type=int, default=4, help='Number of data loading workers')
    parser.add_argument('--image_size', type=int, default=256, help='Resize edge for inference')
    
    args = parser.parse_args()
    main(args)