"""Extract unprojected VideoMAE features for SwanSphere from one ERP video."""
import argparse
import importlib.util
import os
import sys
from functools import partial
from pathlib import Path
from types import MethodType

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
BACKBONE_SHA256 = '5773c881d303426f2f0e906df9842c4ca95fba6a5901849a3e8d9d1ed8f79b5f'



def sdpa_attention(self, x):
    batch, length, _ = x.shape
    bias = None
    if self.q_bias is not None:
        bias = torch.cat((self.q_bias, torch.zeros_like(self.v_bias), self.v_bias))
    qkv = F.linear(x, self.qkv.weight, bias)
    q, k, v = qkv.reshape(batch, length, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4).unbind(0)
    value = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, scale=self.scale)
    return self.proj_drop(self.proj(value.transpose(1, 2).reshape(batch, length, -1)))


class VideoEncoder(nn.Module):
    """The archived ViT-G encoder, using the existing VideoMAEv2 components."""

    def __init__(self, components):
        super().__init__()
        self.patch_embed = components.PatchEmbed(
            img_size=224, patch_size=14, in_chans=3, embed_dim=1408,
            num_frames=16, tubelet_size=2,
        )
        norm = partial(nn.LayerNorm, eps=1e-6)
        self.blocks = nn.ModuleList([
            components.Block(1408, 16, mlp_ratio=48 / 11, qkv_bias=True,
                             norm_layer=norm, init_values=0)
            for _ in range(40)
        ])
        self.norm = norm(1408)

    def forward(self, frames):
        tokens = self.patch_embed(frames)
        tokens = tokens + self.pos_embed.to(tokens)
        for block in self.blocks:
            tokens = block(tokens)
        tokens = self.norm(tokens).float()
        # Keep time and channels while averaging the 4x4 patch blocks.
        return tokens.reshape(-1, 8, 4, 4, 4, 4, 1408).mean((3, 5)).reshape(-1, 8, 16, 1408)


def load_encoder(repository, checkpoint, device):
    model_file = Path(repository) / "models/modeling_finetune.py"
    spec = importlib.util.spec_from_file_location("svac_videomaev2_components", model_file)
    components = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = components
    spec.loader.exec_module(components)
    with torch.device("meta"):
        model = VideoEncoder(components)
    checkpoint = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
    state = checkpoint.get("model", checkpoint.get("module", checkpoint))
    state = {key.removeprefix("encoder."): value for key, value in state.items() if key.startswith("encoder.")}
    if not state:
        raise ValueError("Expected VideoMAEv2 pretraining checkpoint with encoder.* weights")
    model.load_state_dict(state, strict=True, assign=True)
    model.register_buffer("pos_embed", components.get_sinusoid_encoding_table(2048, 1408), persistent=False)
    for block in model.blocks:
        block.attn.forward = MethodType(sdpa_attention, block.attn)
    return model.eval().requires_grad_(False).to(device)


def read_video(path):
    from decord import VideoReader, cpu
    reader = VideoReader(str(path), ctx=cpu(0), num_threads=1)
    fps = float(reader.get_avg_fps())
    if fps < 7.99:
        raise ValueError(f"Source is {fps:g} fps; require genuine >=8 fps video")
    indices = np.rint(np.arange(80) * fps / 8).astype(np.int64)
    if indices[-1] >= len(reader):
        raise ValueError(f"Video too short: {len(reader)} frames at {fps:g} fps")
    pixels = reader.get_batch(indices).asnumpy()
    frames = torch.from_numpy(pixels).permute(0, 3, 1, 2).float().div_(255)
    frames = F.interpolate(frames, size=(224, 224), mode="bilinear", align_corners=False)
    mean = frames.new_tensor(IMAGENET_MEAN).view(1,3,1,1)
    std = frames.new_tensor(IMAGENET_STD).view(1,3,1,1)
    return frames.sub_(mean).div_(std).unsqueeze(0)



@torch.inference_mode()
def encode_views(model, frames, batch_size, dtype):
    # 80 input frames form 9 overlapping 16-frame windows per view.
    windows = torch.stack([view[start:start + 16].permute(1, 0, 2, 3)
                           for view in frames for start in range(0, 65, 8)])
    outputs = []
    for part in windows.split(batch_size):
        with torch.autocast(frames.device.type, dtype=dtype, enabled=dtype != torch.float32):
            outputs.append(model(part).cpu())
    tokens = torch.cat(outputs).reshape(1, 9, 8, 16, 1408)
    features = torch.cat((tokens[:, 0], tokens[:, 1:, 4:].reshape(1, 32, 16, 1408)), dim=1)
    if features.shape != (1, 40, 16, 1408) or not torch.isfinite(features).all():
        raise ValueError("Invalid pooled VideoMAEv2 features")
    return features[0].numpy()




def verify_backbone(checkpoint):
    import hashlib
    h = hashlib.sha256()
    with checkpoint.open('rb') as f:
        for chunk in iter(lambda: f.read(16 << 20), b''):
            h.update(chunk)
    if h.hexdigest() != BACKBONE_SHA256:
        raise ValueError(f'Unexpected VideoMAEv2-G backbone SHA-256: {h.hexdigest()}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', required=True, help='ERP video; samples the first 10 s at 8 fps (original frame rate >= 8)')
    parser.add_argument('--id', help='Feature stem; defaults to the video filename stem')
    parser.add_argument('--output-dir', help='Write <id>.npy here (default: alongside input video)')
    parser.add_argument('--checkpoint', default='third_party/VideoMAEv2/checkpoints/mae-g/vit_g_hybrid_pt_1200e.pth')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--precision', choices=('bf16','fp32'), default='bf16')
    parser.add_argument('--window-batch-size', type=int, default=1, help='Windows per forward pass; 1 conserves VRAM')
    args = parser.parse_args()
    path = ROOT / Path(args.video).expanduser()
    cache = ROOT / Path(args.output_dir).expanduser() if args.output_dir else path.parent
    stem = args.id if args.id is not None else path.stem
    if not stem or stem in ('.','..') or '/' in stem or '\\' in stem or stem.endswith(('.mp4','.npy','.npz','.wav','.opus')):
        parser.error('Expected a clip stem, not a directory or filename with media extension')
    if not path.is_file() or args.window_batch_size < 1:
        parser.error('Expected an existing video and a positive window batch size')
    device = torch.device(args.device)
    if device.type=='cuda' and device.index is not None: torch.cuda.set_device(device)
    if args.precision=='bf16' and (device.type!='cuda' or not torch.cuda.is_bf16_supported()):
        parser.error('Use --precision fp32 for CPU or GPUs without BF16')
    out = cache / f'{stem}.npy'
    if out.exists():raise FileExistsError(f'Feature already exists: {out}; use a new cache or ID')
    ckpt=ROOT / Path(args.checkpoint).expanduser()
    verify_backbone(ckpt)
    frames = read_video(path)
    model = load_encoder(ROOT/'third_party/VideoMAEv2', ckpt, device)
    value = encode_views(model, frames.to(device), args.window_batch_size, torch.bfloat16 if args.precision=='bf16' else torch.float32)
    out.parent.mkdir(parents=True, exist_ok=True)
    from tempfile import NamedTemporaryFile
    with NamedTemporaryFile(dir=out.parent, suffix='.tmp', delete=False) as f:
        temporary = Path(f.name)
    try:
        with temporary.open('wb') as f:np.save(f, value, allow_pickle=False)
        os.link(temporary, out)  # atomic no-overwrite publication of a complete array
    finally:
        temporary.unlink(missing_ok=True)
    print(f'{stem}: {value.shape} {value.dtype} -> {out}', flush=True)


if __name__ == '__main__':
    main()
