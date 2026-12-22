"""DiTAR v8 audio model conditioned on one SVAC-v2 VideoMAE stream."""
from dataclasses import dataclass
import torch
from modules.tts.ditar.ditar_v8 import DiTARModel as DiTARV8Model, ModelArgs as V8ModelArgs
from modules.tts.ditar.svac_video_condition import SVACVideoCondition


@dataclass
class ModelArgs(V8ModelArgs):
    video_input_dim: int = 512
    svac_vid_input_dim: int = 1408
    svac_vid_hidden_dim: int = 384
    svac_embed_dim: int = 512
    svac_projector_frozen: bool = True
    svac_l2_normalize: bool = False
    svac_video_frames: int = 40


class DiTARModel(DiTARV8Model):
    """Preserve v8's audio path; replace only the two-stream video interface.

    Public forward/inference inputs contain ``svac_video_features`` with shape
    [B, 40, 16, 1408] and ``svac_video_lens``. The registered SVAC projector
    produces [B, 40, 512]; the original trainable video projection, four-layer
    video encoder and postnet then produce the LM condition. No audio or video
    backbone is loaded by this constructor.
    """

    def __init__(self, config: ModelArgs):
        if config.video_input_dim != config.svac_embed_dim:
            raise ValueError("video_input_dim must equal the single SVAC embedding width")
        if config.svac_video_frames != 40 or float(config.video_frame_rate) != 4.0:
            raise ValueError("SVAC v9 requires 40 temporal tokens at 4 Hz per 10-second clip")
        super().__init__(config)
        self.svac_video_condition = SVACVideoCondition(
            vid_input_dim=config.svac_vid_input_dim,
            vid_hidden_dim=config.svac_vid_hidden_dim,
            embed_dim=config.svac_embed_dim,
            frozen=config.svac_projector_frozen,
            l2_normalize=config.svac_l2_normalize,
            expected_frames=config.svac_video_frames,
        )

    def _prepare_video_inputs(self, inputs):
        raw = inputs["svac_video_features"]
        expected = (self.config.svac_video_frames, 16, self.config.svac_vid_input_dim)
        if raw.ndim != 4 or tuple(raw.shape[1:]) != expected or raw.shape[0] == 0:
            raise ValueError(f"Expected SVAC video [B, {expected}], got {tuple(raw.shape)}")
        if not torch.is_floating_point(raw):
            raise TypeError("SVAC video features must be floating point")
        lengths = torch.as_tensor(
            inputs["svac_video_lens"], dtype=torch.long, device=raw.device,
        ).reshape(-1)
        if lengths.numel() != raw.shape[0] or (lengths != self.config.svac_video_frames).any():
            # The inherited 40-to-54 alignment assumes a complete 10 s video.
            # Reject partial/padded video instead of silently stretching it.
            raise ValueError("Each SVAC video must contain all 40 valid temporal tokens")
        projected = self.svac_video_condition(raw)
        mask = torch.ones(raw.shape[:2], dtype=torch.long, device=raw.device)
        prepared = dict(inputs)
        prepared.update({
            "video_feats": projected,
            "v_mask": mask,
            # The inherited v4 inference signature reads this key before its
            # virtual video-encoder hook. There is no second feature stream.
            "global_clip_embedding": None,
        })
        return prepared

    def forward_ling_encoder(self, inputs):
        features = inputs["video_feats"]
        if features.ndim != 3 or features.shape[-1] != self.config.svac_embed_dim:
            raise ValueError("The v9 video encoder requires projected single-stream SVAC features")
        mask = inputs["v_mask"]
        embedded = self.video_proj(features)
        encoded = self.video_encoder(
            inputs_embeds=embedded, attention_mask=mask,
        ).last_hidden_state
        return self.video_postnet(encoded), mask


    def inference(
        self, inputs, timesteps=20, seq_cfg_w=(1.4, 3),
        timestep_annealing_w=(1.0, 0.0, 1.0), past_key_values=None,
        use_tqdm=False, max_new_patches=None, temperature=0.0,
        teacher_latent=None, lm_history_source=None, dit_history_source=None,
        initial_noise=None, video_alignment_patches=None,
    ):
        return super().inference(
            self._prepare_video_inputs(inputs), timesteps=timesteps,
            seq_cfg_w=seq_cfg_w, timestep_annealing_w=timestep_annealing_w,
            past_key_values=past_key_values, use_tqdm=use_tqdm,
            max_new_patches=max_new_patches, temperature=temperature,
            teacher_latent=teacher_latent, lm_history_source=lm_history_source,
            dit_history_source=dit_history_source, initial_noise=initial_noise,
            video_alignment_patches=video_alignment_patches,
        )
