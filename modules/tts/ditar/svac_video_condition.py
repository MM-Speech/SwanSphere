"""SVAC video projection restored strictly from the complete DiTAR weights."""
from contextlib import nullcontext
from numbers import Integral

import torch
from torch import nn
from torch.nn import functional as F
from modules.tts.spatial.svac_v2 import ModelArgs, VideoProjector


class SVACVideoCondition(nn.Module):
    """Map [B, 40, 16, 1408] video grids to [B, 40, 512] conditions.

    Each frame preserves its row-major 4 x 4 grid inside VideoProjector. Its
    output already includes the trained LayerNorm; contrastive-loss-only L2
    normalization and interpolation to audio frames are disabled by default.
    DiTAR remains responsible for aligning the 40 video tokens to audio patches.
    """

    def __init__(
        self, vid_input_dim=1408, vid_hidden_dim=384, embed_dim=512,
        frozen=True, l2_normalize=False, expected_frames=40,
    ):
        super().__init__()
        for name, value in (
            ("vid_input_dim", vid_input_dim), ("vid_hidden_dim", vid_hidden_dim),
            ("embed_dim", embed_dim), ("expected_frames", expected_frames),
        ):
            if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        if not isinstance(frozen, bool) or not isinstance(l2_normalize, bool):
            raise TypeError("frozen and l2_normalize must be boolean values")
        if embed_dim % 16:
            raise ValueError("SVAC embed_dim must be divisible by the 16 spatial grid cells")
        self.vid_input_dim = int(vid_input_dim)
        self.vid_hidden_dim = int(vid_hidden_dim)
        self.embed_dim = int(embed_dim)
        self.expected_frames = int(expected_frames)
        self.frozen = frozen
        self.l2_normalize = l2_normalize
        self.projector = VideoProjector(ModelArgs(
            vid_input_dim=self.vid_input_dim,
            vid_hidden_dim=self.vid_hidden_dim,
            embed_dim=self.embed_dim,
        ))
        self.projector.requires_grad_(not self.frozen)
        if self.frozen:
            self.train(False)

    def train(self, mode=True):
        # Parent model.train() must not change a frozen encoder's behavior.
        return super().train(False if self.frozen else mode)


    def forward(self, video_features):
        if not torch.is_tensor(video_features) or video_features.ndim != 4:
            raise ValueError(
                "SVAC video cache must be a tensor [B,T,16,C], "
                f"with T={self.expected_frames} and C={self.vid_input_dim}"
            )
        expected_tail = (self.expected_frames, 16, self.vid_input_dim)
        if video_features.shape[0] <= 0 or tuple(video_features.shape[1:]) != expected_tail:
            raise ValueError(
                f"Expected SVAC VideoMAEv2 cache [B,{self.expected_frames},16,{self.vid_input_dim}], "
                f"got {tuple(video_features.shape)}. Use the unrotated 8-fps ERP / 4-fps "
                "pooled video cache, preserving the 4 x 4 grid."
            )
        if not torch.is_floating_point(video_features):
            raise TypeError("SVAC video cache must contain floating-point features")
        if not torch.isfinite(video_features).all():
            raise ValueError("SVAC video cache contains NaN or Inf")
        weight = self.projector.input_ln.weight
        if video_features.device != weight.device:
            raise ValueError(
                f"SVAC cache is on {video_features.device}, but its projector is on {weight.device}"
            )
        with torch.no_grad() if self.frozen else nullcontext():
            projected = self.projector(video_features.to(dtype=weight.dtype))
            if self.l2_normalize:
                projected = F.normalize(projected.float(), dim=-1).to(projected.dtype)
        if not torch.isfinite(projected).all():
            raise ValueError("SVAC video projection produced NaN or Inf")
        return projected
