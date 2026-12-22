"""Original explicit-noise DPO rollout; no reward or optimizer runtime."""
import math
import torch
from modules.tts.ditar.ditar_v8 import DiTARModel as V8Model, ModelArgs


class DiTARModel(V8Model):
    def _history_with_explicit_noise(self, x, mask, noise):
        if noise.shape != x.shape:
            raise ValueError("LM history noise must have the same [B,T,C] shape as the candidate")
        if noise.device != x.device or not torch.is_floating_point(noise):
            raise ValueError("LM history noise must be floating point on the candidate device")
        gamma = float(self.config.lm_history_noise_infer_gamma)
        if not self.config.use_lm_audio_history or gamma == 0:
            return x
        perturbed = (math.sqrt(1 - gamma) * x.float() + math.sqrt(gamma) * noise.float()).to(x.dtype)
        return torch.where(mask.bool().unsqueeze(-1), perturbed, x)

    def _encode_lm_history(self, x, x_mask, *, inference=False):
        # The original v4 sampler calls this once after each generated patch.
        # Explicit tensor slices avoid RNG-layout changes between sequential
        # sampling and parallel candidate replay.
        rollout_noise = getattr(self, "_dpo_rollout_history_noise", None)
        if inference and rollout_noise is not None:
            begin = self._dpo_rollout_history_cursor
            end = begin + x.shape[1]
            if end > rollout_noise.shape[1]:
                raise RuntimeError("Rollout exhausted its explicit history noise")
            noisy = self._history_with_explicit_noise(x, x_mask, rollout_noise[:, begin:end])
            self._dpo_rollout_history_cursor = end
            encoded, encoded_mask = self.forward_encoder(noisy, x_mask)
            return self.lm_history_bottleneck(encoded), encoded_mask
        return super()._encode_lm_history(x, x_mask, inference=inference)

    @torch.no_grad()
    def dpo_rollout(
        self, inputs, *, initial_noise, lm_history_noise,
        timesteps=32, seq_cfg_w=(1.4, 3.0),
        timestep_annealing_w=(1.0, 0.0, 1.0),
    ):
        """Return full generated latents; each initial_noise batch item is unique.

        initial_noise: [patches, B, patch_size, 128].
        lm_history_noise: [B, patches*patch_size, 128]; the last patch is unused.
        No random number is drawn by the LM history hook.
        """
        if hasattr(self, "_dpo_rollout_history_noise"):
            raise RuntimeError("Nested DPO rollouts are unsupported")
        if initial_noise.ndim != 4 or initial_noise.shape[2:] != (
            self.config.patch_size, self.config.out_channels
        ):
            raise ValueError("initial_noise must be [patches,B,patch_size,128]")
        patches, batch, size, channels = initial_noise.shape
        if tuple(lm_history_noise.shape) != (batch, patches * size, channels):
            raise ValueError("Rollout history noise shape differs from initial_noise")
        if int(timesteps) != timesteps or timesteps <= 0:
            raise ValueError("timesteps must be a positive integer")
        if not torch.isfinite(lm_history_noise).all():
            raise ValueError("LM history noise contains non-finite values")
        was_training = self.training
        self.eval()
        self._dpo_rollout_history_noise = lm_history_noise
        self._dpo_rollout_history_cursor = 0
        try:
            latent, _ = super().inference(
                inputs, timesteps=int(timesteps), seq_cfg_w=tuple(seq_cfg_w),
                timestep_annealing_w=tuple(timestep_annealing_w),
                max_new_patches=patches, initial_noise=initial_noise,
                lm_history_source="generated", dit_history_source="generated",
                use_tqdm=False,
            )
            expected = (patches - 1) * size if self.config.use_lm_audio_history else 0
            if self._dpo_rollout_history_cursor != expected:
                raise RuntimeError("Sampler consumed an unexpected number of history patches")
            return latent
        finally:
            del self._dpo_rollout_history_noise
            del self._dpo_rollout_history_cursor
            self.train(was_training)
