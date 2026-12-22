import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNorm2d(nn.Module):
    """
    Input: (N, C, H, W)
    Normalize over C dimension.
    """
    def __init__(self, num_channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x):
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        # 修复：广播维度为 (1, C, 1, 1) 以匹配 (N, C, H, W)
        x = self.weight[None, :, None, None] * x + self.bias[None, :, None, None]
        return x


class ResBlock2d(nn.Module):
    def __init__(self, in_dim, out_dim, stride=1, kernel_size=3):
        super().__init__()
        padding = kernel_size // 2
        
        self.conv1 = nn.Conv2d(in_dim, out_dim, kernel_size, stride=stride, padding=padding, bias=False)
        self.ln1 = LayerNorm2d(out_dim)
        self.act = nn.GELU()
        
        self.conv2 = nn.Conv2d(out_dim, out_dim, kernel_size, stride=1, padding=padding, bias=False)
        self.ln2 = LayerNorm2d(out_dim)
        
        self.downsample = None
        if stride != 1 or in_dim != out_dim:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_dim, out_dim, kernel_size=1, stride=stride, bias=False),
                LayerNorm2d(out_dim)
            )

    def forward(self, x):
        residual = x
        x = self.conv1(x)
        x = self.ln1(x)
        x = self.act(x)
        x = self.conv2(x)
        x = self.ln2(x)
        if self.downsample is not None:
            residual = self.downsample(residual)
        return x + residual
