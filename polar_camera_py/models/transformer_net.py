import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class BSConv(nn.Module):
    """Blueprint Separable Convolution"""
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(BSConv, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size, stride, padding, 
                              groups=out_channels, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.Hardswish()
        
    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.bn(x)
        x = self.act(x)
        return x

class SuperTokenAttention(nn.Module):
    """Super Token Attention with iterative optimization"""
    def __init__(self, dim, num_heads=8, num_super_tokens=64, qkv_bias=False, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        self.num_super_tokens = num_super_tokens
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        # Token clustering and optimization
        self.token_cluster = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim)
        )
        
        # Attention layers
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        
        # Initialize super tokens
        self.init_super_tokens = nn.Parameter(torch.zeros(1, num_super_tokens, dim))
        nn.init.trunc_normal_(self.init_super_tokens, std=0.02)

    def forward(self, x):
        B, C, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)  # B, HW, C
        
        # Initialize super tokens
        super_tokens = self.init_super_tokens.expand(B, -1, -1)
        
        # Iterative token optimization (Eq. 4-5 in paper)
        for _ in range(2):
            # Compute attention scores (Eq. 4)
            q = self.qkv(super_tokens).reshape(B, self.num_super_tokens, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
            k, v = self.qkv(x).reshape(B, H*W, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)[1:]
            
            # Attention
            attn = (q[0] @ k.transpose(-2, -1)) * self.scale
            attn = attn.softmax(dim=-1)
            attn = self.attn_drop(attn)
            
            # Update super tokens (Eq. 5)
            super_tokens = (attn @ v).transpose(1, 2).reshape(B, self.num_super_tokens, C)
            super_tokens = self.token_cluster(super_tokens)
        
        # Token upsampling (Eq. 7 in paper)
        Q = torch.softmax(x @ super_tokens.transpose(-2, -1) / np.sqrt(C), dim=-1)
        upsampled = Q @ super_tokens  # B, HW, C
        
        # Project and reshape
        upsampled = self.proj(upsampled)
        upsampled = self.proj_drop(upsampled)
        upsampled = upsampled.transpose(1, 2).reshape(B, C, H, W)
        
        return upsampled

class DualAdaptiveNeuralBlock(nn.Module):
    """Dual Adaptive Neural Block"""
    def __init__(self, dim):
        super().__init__()
        self.conv = nn.Conv2d(dim, dim*2, 1)
        self.sigmoid = nn.Sigmoid()
        self.gelu = nn.GELU()
        
    def forward(self, x):
        x1, x2 = self.conv(x).chunk(2, dim=1)
        return self.sigmoid(x1) * self.gelu(x2)

class SelectiveKernelFusion(nn.Module):
    """Selective Kernel Fusion Module"""
    def __init__(self, channels):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels*3, channels//8, 1),
            nn.ReLU(),
            nn.Conv2d(channels//8, channels*3, 1)
        )
        
    def forward(self, b1, b2, b3):
        weights = torch.softmax(self.fc(torch.cat([b1, b2, b3], dim=1)), dim=1)
        return weights[:,0:1]*b1 + weights[:,1:2]*b2 + weights[:,2:3]*b3

class MultiBranchTransformerBlock(nn.Module):
    """Multi-Branch Transformer Block with explicit three branches"""
    def __init__(self, dim, num_heads=8, mlp_ratio=4., qkv_bias=False, drop=0., attn_drop=0.):
        super().__init__()
        
        # Branch 1: Super Token Attention
        self.branch1 = nn.Sequential(
            BSConv(dim, dim),
            SuperTokenAttention(dim, num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop)
        )
        
        # Branch 2: Dual Adaptive Neural Block
        self.branch2 = nn.Sequential(
            BSConv(dim, dim),
            DualAdaptiveNeuralBlock(dim)
        )
        
        # Branch 3: Local Feature Processing
        self.branch3 = BSConv(dim, dim)
        
        # Selective Kernel Fusion
        self.skff = SelectiveKernelFusion(dim)
        
    def forward(self, x):
        # Process through each branch
        b1 = self.branch1(x)
        b2 = self.branch2(x)
        b3 = self.branch3(x)
        
        # Selective kernel fusion
        return self.skff(b1, b2, b3)

class PolarDescatteringNet(nn.Module):
    """Main Network Architecture"""
    def __init__(self, in_channels=4, out_channels=3, dim=64, depth=4, num_heads=8):
        super().__init__()
        self.depth = depth
        self.enc_channels = [dim * (2**i) for i in range(depth)]
        self.conv_in = nn.Conv2d(in_channels, dim, 3, padding=1)
        # Encoder: 每层先MBTB再升通道再下采样
        self.encoder = nn.ModuleList()
        in_ch = dim
        for out_ch in self.enc_channels:
            self.encoder.append(
                nn.Sequential(
                    MultiBranchTransformerBlock(in_ch, num_heads),
                    nn.Conv2d(in_ch, out_ch, 1),
                    nn.AvgPool2d(2)
                )
            )
            in_ch = out_ch
        # Decoder: 严格对齐通道数
        dec_in_channels = self.enc_channels[::-1]
        dec_out_channels = self.enc_channels[::-1][1:] + [dim]
        self.decoder = nn.ModuleList()
        for i in range(depth):
            self.decoder.append(
                nn.Sequential(
                    nn.ConvTranspose2d(dec_in_channels[i], dec_out_channels[i], 3, stride=2, padding=1, output_padding=1),
                    MultiBranchTransformerBlock(dec_out_channels[i], num_heads)
                )
            )
        self.conv_out = nn.Conv2d(dim, out_channels, 3, padding=1)

    def forward(self, x):
        x = self.conv_in(x)
        skip_cons = []
        for block in self.encoder:
            x = block[0](x)
            skip_cons.append(x)      # 保存下采样前的特征
            x = block[1](x)         # 升通道
            x = block[2](x)         # 下采样
        for i, block in enumerate(self.decoder):
            x = block[0](x)
            x = x + skip_cons[-(i+1)]
            x = block[1](x)
        x = self.conv_out(x)
        return x 