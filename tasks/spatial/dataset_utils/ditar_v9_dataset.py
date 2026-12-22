"""Read unprojected VideoMAE arrays for the runtime SVAC video projector."""
from pathlib import Path

import numpy as np
import torch

SHAPE = (40, 16, 1408)


def read_video_features(path):
    path = Path(path)
    if path.suffix.lower() != '.npy':
        raise ValueError(f'Expected a VideoMAE .npy file: {path}')
    raw = np.load(path, mmap_mode='r', allow_pickle=False)
    if raw.shape != SHAPE or raw.dtype != np.float32 or not np.isfinite(raw).all():
        raise ValueError(f'Expected finite float32 unprojected VideoMAE {SHAPE}; got {raw.shape}/{raw.dtype}: {path}')
    return torch.from_numpy(np.array(raw, dtype=np.float32, copy=True))
