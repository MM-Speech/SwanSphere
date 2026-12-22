"""SwanSphere: cached ERP video features to first-order ambisonics (FOA)."""
import argparse
import math
from itertools import chain
import re
import sys
from tempfile import mkdtemp
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
EXP = 'checkpoints/ditar_v9_dpo'
SVAC_CKPT = 'checkpoints/svac_v2/model_ckpt_steps_12000.ckpt'

DEFAULT_EXAMPLE_IDS = ('kMZSoni0etA_30', 'v5f-G9Uu5dE_60', 'Wc_gzO9i38k_507')


def repo(path):
    return ROOT / Path(path).expanduser()


def model_file(value):
    p = repo(value)
    if p.is_dir():
        candidates = [(int(m[1]), f) for f in p.iterdir()
                      if (m := re.fullmatch(r'model_ckpt_steps_(\d+)\.ckpt', f.name)) and f.is_file()]
        if not candidates:
            raise FileNotFoundError(f'No inference weights found in {p}')
        p = max(candidates)[1]
    if not p.is_file() or p.name.endswith('_optm.ckpt'):
        raise ValueError(f'Expected model weights, not an optimizer checkpoint: {p}')
    return p


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group()
    group.add_argument('--id', dest='ids', nargs='+', help='One or more clip stems; by default, run the three bundled examples')
    group.add_argument('--features', type=Path, help='Read one unprojected VideoMAE .npy file directly')
    p.add_argument('--features-dir', '--svac_video_roots', dest='feature_dirs', nargs='+', default=['assets'], help='Flat directories containing <id>.npy, in search order')
    p.add_argument('--ditar_ckpt', default=str(Path(EXP) / 'model_ckpt_steps_300.ckpt'), help='Model file or directory (latest numeric model step, excluding optimizer files)')
    p.add_argument('--svac_ckpt', default=SVAC_CKPT, help='Standalone SVAC v2 weights, loaded once per run; defaults to step 12000')
    p.add_argument('--ditar_config', help='Defaults to config.yaml next to the weights')
    p.add_argument('--vae_config', default='egs/inference/inference_ditar_v8_vae.yaml')
    p.add_argument('--vae_model_dir', help='Override the paired Stable Audio VAE directory')
    p.add_argument('--output_dir', help='Writes <output_dir>/<id>/GG.wav; defaults to outputs/ with a fresh subdirectory on conflict')
    p.add_argument('--output', help='Explicit WAV path for one clip')
    p.add_argument('--overwrite', action='store_true', help='Allow overwriting existing WAV files')
    p.add_argument('--timesteps', type=int, default=20, help='Euler steps per generated patch')
    p.add_argument('--seq_cfg_w', type=float, nargs=2, default=(1.4, 3.0), metavar=('SEMANTIC','HISTORY'))
    p.add_argument('--seed', type=int, default=42, help='Noise seed applied independently to every clip (default: 42)')
    p.add_argument('--device', default='cuda')
    p.add_argument('--precision', choices=('bf16','fp32'), default='bf16')
    p.add_argument('--attention', choices=('sdpa','flash_attention_2','eager'), default='sdpa', help='SDPA is built into PyTorch; FlashAttention 2 is optional')
    return p.parse_args()


def run(args):
    import numpy as np
    import soundfile as sf
    import torch
    import yaml
    from modules.foa_vae.stable_audio_pair import StableAudioPairCodec
    from modules.tts.ditar.ditar_v9_dpo import DiTARModel, build_model_args_v9_dpo
    from tasks.spatial.dataset_utils.ditar_v9_dataset import read_video_features

    explicit = repo(args.features) if args.features is not None else None
    ids = [explicit.stem] if explicit is not None else (args.ids or DEFAULT_EXAMPLE_IDS)
    if len(set(ids)) != len(ids) or any(not i or i in ('.','..') or '/' in i or '\\' in i or i.endswith(('.mp4','.npy','.npz','.wav','.opus')) for i in ids):
        raise ValueError('Provide unique filename stems, not paths or file extensions.')
    if args.output and len(ids) != 1:
        raise ValueError('--output requires exactly one clip')
    if args.timesteps < 1 or not all(math.isfinite(x) for x in args.seq_cfg_w):
        raise ValueError('Expected positive timesteps and finite guidance weights')
    if args.output:
        paths = [repo(args.output)]
    else:
        output_dir = repo(args.output_dir or 'outputs')
        paths = [output_dir / clip_id / 'GG.wav' for clip_id in ids]
        if args.output_dir is None and not args.overwrite and any(p.exists() for p in paths):
            output_dir = Path(mkdtemp(prefix='run-', dir=output_dir))
            paths = [output_dir / clip_id / 'GG.wav' for clip_id in ids]
            print(f'Existing WAVs preserved; this run writes to {output_dir}', flush=True)
    for out in paths:
        if out.suffix.lower() != '.wav':
            raise ValueError(f'Expected a .wav output: {out}')
        if out.exists() and not args.overwrite:
            raise FileExistsError(f'{out} already exists; select another output or pass --overwrite')
    device = torch.device(args.device)
    if device.type == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA not available. Use a CUDA-enabled PyTorch/device, or --device cpu --precision fp32.')
        if device.index is not None: torch.cuda.set_device(device)
        if args.precision == 'bf16' and not torch.cuda.is_bf16_supported():
            raise ValueError('This device does not support bf16; use --precision fp32 --attention sdpa')
    if device.type != 'cuda' and args.precision != 'fp32':
        raise ValueError('For CPU inference specify --precision fp32')
    if args.attention == 'flash_attention_2' and (device.type != 'cuda' or args.precision != 'bf16'):
        raise ValueError('FlashAttention 2 requires CUDA and bf16 here')
    ckpt = model_file(args.ditar_ckpt)
    cfgfile = repo(args.ditar_config) if args.ditar_config else ckpt.parent/'config.yaml'
    hp = yaml.safe_load(cfgfile.read_text())
    if hp.get('model_ver') != 9 or hp.get('latent_dim') != 128 or hp.get('latent_norm', False) or hp.get('vae_backend')!='stable_audio_pair' or hp.get('latent_frames')!=215:
        raise ValueError('Expected the native v9 DPO, 215-frame, unnormalized 128-D paired VAE configuration')
    cfg = build_model_args_v9_dpo(dict(hp, gradient_checkpointing=False))
    cfg.attn_implementation = args.attention
    if cfg.patch_size != 4 or cfg.svac_video_frames != 40 or not cfg.use_lm_audio_history:
        raise ValueError('Unexpected patch size, SVAC length, or LM history configuration')
    # Read the first raw encoding before loading the standalone SVAC checkpoint.
    # Stream subsequent clips; keep only one extra input on the CPU, irrespective of batch size.
    def inputs():
        roots = [repo(p) for p in args.feature_dirs]
        for clip_id, out in zip(ids, paths):
            path = explicit if explicit is not None else next(
                (root / f'{clip_id}.npy' for root in roots if (root / f'{clip_id}.npy').is_file()), None)
            if path is None or not path.is_file():
                raise FileNotFoundError(f'No VideoMAE .npy found for {clip_id}: {explicit or roots}')
            raw = read_video_features(path)
            print(f'Read VideoMAE encoding: {path.name} {tuple(raw.shape)}', flush=True)
            yield clip_id, out, raw

    stream = inputs()
    first_input = next(stream)
    vae_cfg = yaml.safe_load(repo(args.vae_config).read_text())
    if (vae_cfg.get('vae_backend'), vae_cfg.get('sample_rate'), vae_cfg.get('expected_channels'), vae_cfg.get('latent_dim'), vae_cfg.get('normalize_mode')) != ('stable_audio_pair',44100,4,128,'none'):
        raise ValueError('VAE configuration does not match this checkpoint')
    vae_dir = repo(args.vae_model_dir or vae_cfg['model_dir'])
    policy = DiTARModel(cfg)
    state = torch.load(ckpt, map_location='cpu', mmap=True, weights_only=True)['model']
    policy.load_state_dict(state, strict=True)
    print(f'Loaded {len(state)} model state entries strictly (SVAC projector included).', flush=True)
    full = torch.load(repo(args.svac_ckpt), weights_only=True, map_location='cpu', mmap=True)['model']
    prefix = 'vid_projector.'
    video = {k[len(prefix):]: v for k, v in full.items() if k.startswith(prefix)}
    projector = policy.svac_video_condition.projector
    if set(video) != set(projector.state_dict()):
        raise ValueError('Standalone SVAC v2 is missing expected video parameters, or has extra keys')
    # The pretrained SVAC file is FP32. The released policy stored the same
    # frozen projector in BF16; keep the policy precision and reject drift.
    for k, value in video.items():
        embedded = state['svac_video_condition.projector.' + k]
        if value.shape != embedded.shape or not torch.equal(value.to(embedded.dtype), embedded):
            raise ValueError(f'Standalone SVAC does not match the policy video branch: {k}')
        video[k] = value.to(embedded.dtype)
    projector.load_state_dict(video, strict=True)
    print(f'Verified and loaded {len(video)} standalone SVAC video tensors.', flush=True)
    del full, video
    del state
    policy.eval().requires_grad_(False).to(device=device, dtype=torch.float32)
    codec = StableAudioPairCodec(vae_dir).eval().requires_grad_(False).to(device=device, dtype=torch.float32)
    with torch.inference_mode():
        for sample_id, out, raw in chain((first_input,), stream):
            seed = args.seed
            # The fixed-noise evaluation protocol draws independent streams on CPU.
            init = torch.randn(54,4,128, generator=torch.Generator().manual_seed(seed), dtype=torch.float32)[:,None].to(device)
            hist = torch.randn(216,128, generator=torch.Generator().manual_seed(seed+1_000_003), dtype=torch.float32)[None].to(device)
            condition = {'svac_video_features':raw.unsqueeze(0).to(device), 'svac_video_lens':torch.tensor([40], device=device)}
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=args.precision=='bf16', cache_enabled=False):
                z = policy.dpo_rollout(condition, initial_noise=init, lm_history_noise=hist, timesteps=args.timesteps, seq_cfg_w=tuple(args.seq_cfg_w), timestep_annealing_w=(1.0,0.0,1.0))
            if z.shape != (1,216,128) or not torch.isfinite(z).all():
                raise RuntimeError('Invalid generated latent')
            wave = codec.decode(z[:, :215].float().transpose(1,2).contiguous())[0].float().cpu().numpy()
            if wave.shape != (4,215*codec.downsample_factor) or not np.isfinite(wave).all():
                raise RuntimeError(f'Invalid decoded four-channel waveform: {wave.shape}')
            out.parent.mkdir(exist_ok=True, parents=True)
            with out.open('wb' if args.overwrite else 'xb') as f:
                sf.write(f, wave.T, codec.sample_rate, format='WAV', subtype='FLOAT')
            print(f'{sample_id} (seed={seed}): {wave.shape[1]} samples, {codec.sample_rate} Hz, 4 channels (W,Y,Z,X) -> {out}', flush=True)


if __name__ == '__main__':
    run(parse_args())
