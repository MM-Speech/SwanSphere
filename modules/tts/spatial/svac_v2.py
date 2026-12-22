from dataclasses import dataclass

import torch
from torch import nn
from modules.tts.spatial.svac import LayerNorm2d, ResBlock2d


@dataclass
class ModelArgs:
    vid_input_dim: int = 1408
    vid_hidden_dim: int = 384
    foa_latent_dim: int = 128
    foa_hidden_dim: int = 512
    embed_dim: int = 512
    temperature: float = 0.07


class VideoProjector(nn.Module):
    def __init__(self, hp):
        super().__init__()
        if hp.embed_dim % 16:
            raise ValueError("Video embedding dimension must be divisible by 16")
        self.input_ln = nn.LayerNorm(hp.vid_input_dim)
        self.pre_compress = nn.Sequential(
            nn.Conv2d(hp.vid_input_dim, hp.vid_hidden_dim, 1, bias=False),
            LayerNorm2d(hp.vid_hidden_dim), nn.GELU(),
        )
        self.stage1 = ResBlock2d(hp.vid_hidden_dim, hp.vid_hidden_dim)
        self.stage2 = ResBlock2d(hp.vid_hidden_dim, hp.vid_hidden_dim)
        self.final_conv = ResBlock2d(hp.vid_hidden_dim, hp.embed_dim // 16)
        self.final_ln = nn.LayerNorm(hp.embed_dim)

    def forward(self, x):
        batch, frames, cells, channels = x.shape
        if cells != 16:
            raise ValueError("SVAC v2 expects the pooled 4 x 4 video grid")
        x = self.input_ln(x).reshape(batch * frames, cells, channels)
        x = x.transpose(1, 2).reshape(batch * frames, channels, 4, 4)
        x = self.final_conv(self.stage2(self.stage1(self.pre_compress(x))))
        return self.final_ln(x.flatten(1)).reshape(batch, frames, -1)
