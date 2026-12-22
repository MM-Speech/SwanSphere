"""Autoregressive latent sampler and backbone shared by v4/v8/v9."""
import math
from dataclasses import dataclass, field
from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F
from einops import rearrange, repeat
import torchdiffeq

from modules.commons.hf.transformer import TransformerEncoderModel, TransformerDecoderModel
from modules.commons.hf.transformer_config import TransformerConfig
from modules.commons.hf.transformer_dit import TransformerDiTModel
from modules.commons.hf.transformer_dit_config import TransformerDiTConfig


@dataclass
class ModelArgs:    
    # text -> video token
    text_vocab_size: int = None
    text_dim: int = 1024
    video_input_dim: int = 512*2

    # audio
    patch_size: int = 4
    # This version accepts either no DiT latent-context history (0) or exactly
    # the immediately preceding latent patch (1).  Raw history tokens are never
    # concatenated to the current noisy patch.
    ctx_n_patches: int = 1
    # Width of the information bottleneck extracted from the previous DiT
    # latent patch before it is injected into DiT through AdaLN.
    dit_history_embedding_dim: int = 64
    # Total probability that an available DiT latent-context history embedding
    # is replaced by the learned null embedding.  This includes the fully
    # unconditional CFG branch and is 0.3 by design for this experiment.
    dit_history_dropout_prob: float = 0.3
    add_vad_mask: bool = False

    # caption
    caption_dim: int = 1024
    use_caption_encoder: bool = True
    exist_caption: bool = False
    crossattn_n_layers: int = 24
    
    # encoder
    encoder_dim: int = 1024
    encoder_n_layers: int = 6
    encoder_n_heads: int = 16
    encoder_n_kv_heads: int = 8
    
    # lm
    # False removes audio-patch feedback from LM in both training/inference.
    # Keep BOS, causal video-token attention/KV cache, and DiT e_ctx unchanged.
    use_lm_audio_history: bool = True
    lm_dim: int = 1024
    lm_enc_n_layers: int = 2
    lm_dec_n_layers: int = 36
    lm_n_heads: int = 16
    lm_n_kv_heads: int = 8
    
    # stop clf
    focal_loss_alpha: float = 0.99
    focal_loss_gamma: float = 1.5
    
    # decoder
    decoder_dim: int = 1024
    decoder_n_layers: int = 6
    decoder_n_heads: int = 16
    decoder_n_kv_heads: int = 8
    training_patch_keep_ratio: float = -1.0

    # Probability of the fully unconditional CFG branch.  It must not exceed
    # dit_history_dropout_prob so unconditional samples are a subset of the
    # samples whose DiT latent-history embedding is null.
    cfg_unconditional_dropout: float = 0.15

    # Continuously perturb the clean previous DiT latent patch on a
    # subset of full-CFG patches; the other full-CFG patches stay exactly clean.
    dit_ctx_corrupt_prob: float = 0.5
    # Noise RMS is scaled by the per-channel std of real z_ctx and by a ratio
    # sampled independently for every patch from [min, max].
    dit_ctx_noise_ratio_min: float = 0.0
    dit_ctx_noise_ratio_max: float = 0.25
    # Linearly ramp both ratio bounds from zero over this many training forwards.
    dit_ctx_noise_warmup_steps: int = 5000

    # Directly supervise the same post-lm_postnet h that conditions DiT.
    # ``audio_semantic_encoder`` selects the frozen sequence teacher owned by
    # the task: official M2D-CLAP frame features or ATST-Frame features.
    use_audio_semantic_supervision: bool = False
    audio_semantic_encoder: str = "m2d_clap"
    # M2D-CLAP p16x16 uses the official 5 * 768 concatenation by default.
    audio_semantic_embedding_dim: int = 3840
    
    # latent
    in_channels: int = 64
    out_channels: int = 64

    # trainging
    do_checkpoint: bool = False
    warm_up_lm: bool = False
    attn_implementation: str = 'flash_attention_2'
    instruction_finetuning: bool = False


class DiTARModel(nn.Module):
    def __init__(self, config: ModelArgs):
        super().__init__()
        self.config = self.hp = config

        if config.ctx_n_patches not in {0, 1}:
            raise ValueError(
                "Bottlenecked DiT history supports ctx_n_patches in {0, 1}, "
                f"got {config.ctx_n_patches}"
            )
        if config.dit_history_embedding_dim <= 0:
            raise ValueError("dit_history_embedding_dim must be positive")
        if not 0 <= config.dit_history_dropout_prob <= 1:
            raise ValueError("dit_history_dropout_prob must be in [0, 1]")
        if not 0 <= config.cfg_unconditional_dropout <= 1:
            raise ValueError("cfg_unconditional_dropout must be in [0, 1]")
        if config.cfg_unconditional_dropout > config.dit_history_dropout_prob:
            raise ValueError(
                "cfg_unconditional_dropout must not exceed "
                "dit_history_dropout_prob because unconditional samples must "
                "also use null DiT history"
            )
        if not 0 <= config.dit_ctx_corrupt_prob <= 1:
            raise ValueError("dit_ctx_corrupt_prob must be in [0, 1]")
        if config.dit_ctx_noise_ratio_min < 0:
            raise ValueError("dit_ctx_noise_ratio_min must be non-negative")
        if config.dit_ctx_noise_ratio_max < config.dit_ctx_noise_ratio_min:
            raise ValueError(
                "dit_ctx_noise_ratio_max must be no smaller than "
                "dit_ctx_noise_ratio_min"
            )
        if config.dit_ctx_noise_warmup_steps < 0:
            raise ValueError("dit_ctx_noise_warmup_steps must be non-negative")
        if config.audio_semantic_encoder not in {"m2d_clap", "atst_frame"}:
            raise ValueError(
                "audio_semantic_encoder must be 'm2d_clap' or 'atst_frame', "
                f"got {config.audio_semantic_encoder!r}"
            )
        if (
            config.use_audio_semantic_supervision
            and config.audio_semantic_embedding_dim <= 0
        ):
            raise ValueError(
                "audio_semantic_embedding_dim must be positive when audio "
                "semantic supervision is enabled, got "
                f"{config.audio_semantic_embedding_dim}"
            )
        
        # linguistic
        # self.text_embedder = nn.Embedding(config.text_vocab_size, config.text_dim)
        self.video_proj = nn.Linear(config.video_input_dim, config.lm_dim)
        self.video_encoder = TransformerEncoderModel(TransformerConfig(
            vocab_size=0, hidden_size=config.lm_dim, 
            intermediate_size=config.lm_dim * 4, num_hidden_layers=4, 
            num_attention_heads=16, num_key_value_heads=8, head_dim=config.lm_dim // 16,
            attn_implementation=config.attn_implementation, pad_token_id=0,
            rope_scaling={"rope_type": "linear", "factor": 1.0}
        ))
        
        self.video_postnet = nn.Linear(config.text_dim, config.lm_dim, bias=False)
        
        
        # semantic
        if config.use_caption_encoder:
            self.caption_lm_proj = nn.Linear(config.caption_dim, config.lm_dim)
            self.caption_decoder_proj = nn.Linear(config.caption_dim, config.decoder_dim)
            self.caption_encoder = TransformerEncoderModel(TransformerConfig(
                vocab_size=0, hidden_size=config.lm_dim, 
                intermediate_size=config.lm_dim * 4, num_hidden_layers=config.lm_enc_n_layers, 
                num_attention_heads=16, num_key_value_heads=8, head_dim=config.lm_dim // config.lm_n_heads,
                attn_implementation=config.attn_implementation, pad_token_id=0,
                rope_scaling={"rope_type": "linear", "factor": 1.0}
            ))
            # raise NotImplementedError
        
        # encoder 编码latent，得到初步的h
        self.encoder_prenet = nn.Linear(config.in_channels, config.encoder_dim)
        self.encoder = TransformerEncoderModel(TransformerConfig(
            vocab_size=0, hidden_size=config.encoder_dim, 
            intermediate_size=config.encoder_dim * 4, num_hidden_layers=config.encoder_n_layers, 
            num_attention_heads=config.encoder_n_heads, num_key_value_heads=config.encoder_n_kv_heads, 
            head_dim=config.encoder_dim // config.encoder_n_heads,
            attn_implementation=config.attn_implementation, pad_token_id=0,
            rope_scaling={"rope_type": "linear", "factor": 1.0}
        ))
        self.encoder_cls_token = nn.Parameter(torch.randn((1, 1, config.encoder_dim)))
        self.encoder_postnet = nn.Linear(config.encoder_dim, config.lm_dim, bias=False)
        if not config.use_lm_audio_history:
            # Keep weights/keys for checkpoint compatibility, but do not train
            # or execute the now-unused LM audio-patch encoder.
            for module in (self.encoder_prenet, self.encoder, self.encoder_postnet):
                module.requires_grad_(False)
            self.encoder_cls_token.requires_grad_(False)
        
        # lm 进一步处理 h
        self.lm = TransformerDecoderModel(TransformerConfig(
            vocab_size=0, hidden_size=config.lm_dim, 
            intermediate_size=config.lm_dim * 4, num_hidden_layers=config.lm_dec_n_layers, 
            num_attention_heads=config.lm_n_heads, num_key_value_heads=config.lm_n_kv_heads, 
            head_dim=config.lm_dim // config.lm_n_heads, 
            use_dynamic_cross_gate=True, use_gated_attention=True,
            num_cross_attention_layers=config.lm_dec_n_layers if config.use_caption_encoder else 0,
            attn_implementation=config.attn_implementation, pad_token_id=0,
            rope_scaling={"rope_type": "linear", "factor": 1.0}
        ))
        self.lm.checkpoint_activations = config.do_checkpoint
        self.speech_start_token = nn.Parameter(torch.randn((1, 1, config.lm_dim)))
        self.lm_head = nn.Linear(config.lm_dim, config.lm_dim)
        self.lm_postnet = nn.Linear(config.lm_dim, config.decoder_dim, bias=False)
        if config.warm_up_lm:
            self.lm_input = nn.Linear(config.in_channels, config.lm_dim, bias=False)
            self.lm_output = nn.Linear(config.lm_dim, config.out_channels, bias=False)
            
        # decoder  dit部分
        self.decoder = TransformerDiTModel(TransformerDiTConfig(
            hidden_size=config.decoder_dim,
            intermediate_size=config.decoder_dim * 4, num_hidden_layers=config.decoder_n_layers,
            num_attention_heads=config.decoder_n_heads, num_key_value_heads=config.decoder_n_kv_heads,
            head_dim=config.decoder_dim // config.decoder_n_heads,
            use_dynamic_cross_gate=True,
            num_cross_attention_layers=config.decoder_n_layers if config.use_caption_encoder else 0,
            attn_implementation=config.attn_implementation, is_decoder=True,
            pad_token_id=0,
            rope_scaling={"rope_type": "linear", "factor": 1.0}
        ))
        self.decoder.gradient_checkpointing = config.do_checkpoint
        self.decoder_prenet = nn.Linear(config.in_channels, config.decoder_dim)
        self.ctx_mask_embed = nn.Embedding(2, config.decoder_dim)
        self.decoder_postnet = nn.Linear(config.decoder_dim, config.out_channels)

        # Compress the immediately preceding latent patch [P, C_lat] into one
        # low-bandwidth embedding.  DiT never receives the raw history tokens.
        # Keeping the hidden width modest prevents the MLP from bypassing the
        # requested 64-D information bottleneck internally.
        history_input_dim = config.patch_size * config.in_channels
        history_hidden_dim = max(2 * config.dit_history_embedding_dim, 64)
        self.dit_history_encoder = nn.Sequential(
            nn.LayerNorm(history_input_dim),
            nn.Linear(history_input_dim, history_hidden_dim),
            nn.SiLU(),
            nn.Linear(history_hidden_dim, config.dit_history_embedding_dim),
            nn.LayerNorm(config.dit_history_embedding_dim),
        )
        self.dit_history_null = nn.Parameter(
            torch.randn(1, config.dit_history_embedding_dim) * 0.02
        )
        self.dit_history_adaln_norm = nn.LayerNorm(
            config.dit_history_embedding_dim,
            elementwise_affine=False,
        )
        self.dit_history_adaln_proj = nn.Linear(
            config.dit_history_embedding_dim,
            config.decoder_dim,
            bias=False,
        )
        # The new path is neutral for an old/random DiT at initialization.  Its
        # adapter still receives diffusion gradients on the first update.
        nn.init.zeros_(self.dit_history_adaln_proj.weight)

        # Map the LM condition into the shared AdaLN conditioning stream used
        # by every DiT block and the final AdaLN.  Normalizing first prevents
        # the rapidly growing LM-hidden norm from dominating the timestep
        # embedding.  A zero-initialized, bias-free connector makes this path
        # exactly neutral at initialization while still allowing its weights
        # to receive gradients from the diffusion loss on the first update.
        self.h_adaln_norm = nn.LayerNorm(
            config.decoder_dim, elementwise_affine=False
        )
        self.h_adaln_proj = nn.Linear(
            config.decoder_dim, config.decoder_dim, bias=False
        )
        nn.init.zeros_(self.h_adaln_proj.weight)

        # This head reads the exact 1024-D h used by DiT.  The frozen teacher
        # target is computed by the task and passed in as
        # ``audio_semantic_embeddings``.  M2D-CLAP therefore implements the
        # requested 1024 -> 3840 projection without changing h itself.
        if config.use_audio_semantic_supervision:
            self.h_audio_semantic_norm = nn.LayerNorm(
                config.decoder_dim, elementwise_affine=False
            )
            self.h_audio_semantic_proj = nn.Linear(
                config.decoder_dim,
                config.audio_semantic_embedding_dim,
                bias=False,
            )
        
        from modules.tts.f5_dit.f5_modules import TimestepEmbedding
        self.f5_time_embed = TimestepEmbedding(config.decoder_dim)

        # Keep the corruption warmup resumable without introducing a trainable
        # parameter.  One increment corresponds to one training forward on
        # every DDP rank; evaluation/inference does not advance this counter.
        self.register_buffer(
            "_dit_ctx_noise_train_step",
            torch.zeros((), dtype=torch.long),
            persistent=True,
        )

    def _h_to_adaln_condition(self, h: torch.Tensor) -> torch.Tensor:
        """Project one LM hidden condition per patch into DiT AdaLN space."""
        if h.ndim == 3:
            if h.shape[1] != 1:
                raise ValueError(
                    f"Expected a single LM condition token, got {tuple(h.shape)}"
                )
            h = h[:, 0]
        elif h.ndim != 2:
            raise ValueError(
                f"Expected LM condition [B, C] or [B, 1, C], got {tuple(h.shape)}"
            )

        h = self.h_adaln_norm(h.float()).to(self.h_adaln_proj.weight.dtype)
        return self.h_adaln_proj(F.silu(h))

    def _dit_history_to_adaln_condition(
        self,
        e_ctx: torch.Tensor,
    ) -> torch.Tensor:
        """Project one bottlenecked DiT-history embedding into AdaLN space."""
        if e_ctx.ndim == 3:
            if e_ctx.shape[1] != 1:
                raise ValueError(
                    "Expected one DiT-history embedding, got "
                    f"{tuple(e_ctx.shape)}"
                )
            e_ctx = e_ctx[:, 0]
        elif e_ctx.ndim != 2:
            raise ValueError(
                "Expected DiT-history embedding [B, D] or [B, 1, D], got "
                f"{tuple(e_ctx.shape)}"
            )

        e_ctx = self.dit_history_adaln_norm(e_ctx.float()).to(
            self.dit_history_adaln_proj.weight.dtype
        )
        return self.dit_history_adaln_proj(F.silu(e_ctx))

    def _null_dit_history_embedding(
        self,
        batch_size: int,
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        return self.dit_history_null.to(device=device, dtype=dtype).expand(
            batch_size, -1
        )

    def _encode_dit_history_patch(
        self,
        history_patch: torch.Tensor,
        history_token_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Encode a masked previous latent patch into the 64-D bottleneck."""
        if history_patch.ndim != 3:
            raise ValueError(
                "Expected history_patch [B, P, C], got "
                f"{tuple(history_patch.shape)}"
            )
        expected_tail = (self.config.patch_size, self.config.in_channels)
        if tuple(history_patch.shape[1:]) != expected_tail:
            raise ValueError(
                f"Expected history_patch tail {expected_tail}, got "
                f"{tuple(history_patch.shape[1:])}"
            )
        if tuple(history_token_mask.shape) != tuple(history_patch.shape[:2]):
            raise ValueError(
                "history_token_mask must match history_patch[:2], got "
                f"{tuple(history_token_mask.shape)} versus "
                f"{tuple(history_patch.shape[:2])}"
            )

        masked_patch = history_patch * history_token_mask[..., None].to(
            history_patch.dtype
        )
        flattened = masked_patch.reshape(masked_patch.shape[0], -1)
        return self.dit_history_encoder(flattened)


        



        
    def forward_ling_encoder(self, inputs):
        video_feats = inputs["video_feats"]
        global_video_feats = inputs["global_clip_embedding"]
        video_feats = torch.cat([video_feats, global_video_feats], dim=-1)
        v_embed = self.video_proj(video_feats)
        v_mask = inputs["v_mask"]
        x_vid = self.video_encoder(inputs_embeds=v_embed, attention_mask=v_mask).last_hidden_state
        x_vid = self.video_postnet(x_vid)       
        return x_vid, v_mask
    
    def _encode_lm_history(self, x, x_mask, *, inference=False):
        # Extension point for LM-only history processing. Base v4 keeps its
        # original LocEnc behavior; DiT history and flow targets stay separate.
        return self.forward_encoder(x, x_mask)

    def forward_encoder(self, x, x_mask):        
        x = self.encoder_prenet(x)
        bsz = x.shape[0]

        x = rearrange(x, "b (t p) c -> (b t) p c", p=self.config.patch_size)
        x_mask = rearrange(x_mask, "b (t p) -> (b t) p", p=self.config.patch_size)
        
        x = torch.cat([self.encoder_cls_token.repeat(x.shape[0], 1, 1), x], dim=1)
        x_mask = torch.cat([torch.ones((x.shape[0], 1)).to(x_mask), x_mask], dim=1)
        
        x = self.encoder(inputs_embeds=x, attention_mask=x_mask).last_hidden_state
        
        x = x[:, 0:1, :]
        x_mask = x_mask[:, 0:1]
        
        x = rearrange(x, "(b t) p c -> b (t p) c", b=bsz)
        x_mask = rearrange(x_mask, "(b t) p -> b (t p)", b=bsz)
        
        x = self.encoder_postnet(x)
        
        return x, x_mask
    
    def inference(self, inputs, timesteps=20, seq_cfg_w=(1.4, 3), timestep_annealing_w=(1.0, 0.0, 1.0),
                  past_key_values=None, use_tqdm=False, max_new_patches=None, temperature=0.0,
                  teacher_latent=None, lm_history_source=None, dit_history_source=None,
                  initial_noise=None, video_alignment_patches=None):
        video_feats = inputs['video_feats']
        # 确保 mask 类型为 long
        v_mask = inputs.get('v_mask', torch.ones(video_feats.shape[:2], device=video_feats.device).long())
        bsz, device = video_feats.size(0), video_feats.device
        ctx_n_patches, patch_size = self.config.ctx_n_patches, self.config.patch_size

        # Keep the original teacher_latent-only call backward compatible: when
        # neither source is specified, teacher_latent means teacher forcing for
        # both feedback paths; without it both paths are free-running.
        if lm_history_source is None:
            lm_history_source = "teacher" if teacher_latent is not None else "generated"
        if dit_history_source is None:
            dit_history_source = "teacher" if teacher_latent is not None else "generated"
        lm_history_source = str(lm_history_source).lower()
        dit_history_source = str(dit_history_source).lower()
        valid_history_sources = {"teacher", "generated"}
        if lm_history_source not in valid_history_sources:
            raise ValueError(
                f"lm_history_source must be one of {sorted(valid_history_sources)}, "
                f"got {lm_history_source!r}"
            )
        if dit_history_source not in valid_history_sources:
            raise ValueError(
                f"dit_history_source must be one of {sorted(valid_history_sources)}, "
                f"got {dit_history_source!r}"
            )
        if (
            (self.config.use_lm_audio_history and lm_history_source == "teacher")
            or dit_history_source == "teacher"
        ) and teacher_latent is None:
            raise ValueError(
                "teacher_latent is required when an enabled history source is 'teacher'"
            )

        # Predictions are always recorded in the returned sequence. Teacher
        # patches, when requested, are used only as the feedback history for a
        # later step and never replace the current prediction.
        teacher_patches = None
        if teacher_latent is not None:
            if teacher_latent.ndim != 3:
                raise ValueError(
                    f"teacher_latent must be [B, T, C], got {tuple(teacher_latent.shape)}"
                )
            if teacher_latent.shape[0] != bsz:
                raise ValueError(
                    f"teacher_latent batch {teacher_latent.shape[0]} != video batch {bsz}"
                )
            if teacher_latent.shape[-1] != self.config.out_channels:
                raise ValueError(
                    f"teacher_latent channels {teacher_latent.shape[-1]} != "
                    f"model channels {self.config.out_channels}"
                )
            if teacher_latent.shape[1] % patch_size != 0:
                raise ValueError(
                    f"teacher_latent length {teacher_latent.shape[1]} must be "
                    f"divisible by patch_size={patch_size}"
                )
            teacher_latent = teacher_latent.to(device=device)
            teacher_patches = rearrange(
                teacher_latent,
                "b (t p) c -> b t p c",
                p=patch_size,
            )
        
        global_clip_embedding = inputs['global_clip_embedding']
        
        # 编码视频
        x_vid, _ = self.forward_ling_encoder({"video_feats": video_feats, "v_mask": v_mask, "global_clip_embedding": global_clip_embedding})
        T_vid_raw = x_vid.shape[1]

        # 计算目标音频长度
        if max_new_patches is not None:
            T_aud = max_new_patches
        elif teacher_patches is not None:
            T_aud = teacher_patches.shape[1]
        else:
            scale_factor = getattr(self.config, 'patches_per_frame', 21.53 / (4.0 * self.config.patch_size))
            T_aud = max(1, math.ceil(T_vid_raw * scale_factor))
        if teacher_patches is not None and teacher_patches.shape[1] < T_aud:
            raise ValueError(
                f"teacher_latent contains {teacher_patches.shape[1]} patches, "
                f"but inference requested {T_aud}"
            )
        if initial_noise is not None:
            expected_noise_shape = (
                T_aud,
                bsz,
                patch_size,
                self.config.out_channels,
            )
            if tuple(initial_noise.shape) != expected_noise_shape:
                raise ValueError(
                    f"initial_noise must be [T_aud, B, P, C] with shape "
                    f"{expected_noise_shape}, got {tuple(initial_noise.shape)}"
                )
            if not torch.is_floating_point(initial_noise):
                raise TypeError(
                    f"initial_noise must be floating point, got {initial_noise.dtype}"
                )
            if not torch.isfinite(initial_noise).all():
                raise ValueError("initial_noise contains NaN or Inf")
            initial_noise = initial_noise.to(device=device)

        # A sampled prefix must keep the full clip's video timeline instead of
        # stretching the complete video over only max_new_patches audio tokens.
        alignment_patches = T_aud if video_alignment_patches is None else video_alignment_patches
        if (type(alignment_patches) is not int or alignment_patches < T_aud
                or alignment_patches <= 0):
            raise ValueError("video_alignment_patches must be an integer >= generated patch count")
        # 显式对齐
        step_indices = torch.arange(T_aud, device=device).float()
        vid_indices = (step_indices * T_vid_raw / alignment_patches).floor().long().clamp(max=T_vid_raw - 1)
        x_vid_aligned = x_vid[:, vid_indices, :] # [B, T_aud, C]

        # ===========================
        # 2. 初始化状态
        # ===========================
        # A. LM 初始输入: Start + Video[0]
        current_token = self.speech_start_token.expand(bsz, 1, -1)
        lm_input = current_token + x_vid_aligned[:, 0:1, :]
        
        # B. DiT latent-context history.  Keep only the previous raw patch as
        # state; it is compressed once to e_ctx before each ODE solve and is
        # never concatenated to the noisy current-patch tokens.
        dit_history_patch = torch.zeros(
            bsz,
            patch_size,
            self.config.out_channels,
            device=device,
        )
        dit_history_available = torch.zeros(
            bsz,
            1,
            device=device,
            dtype=torch.bool,
        )
        
        # C. KV Cache
        past_key_values = None

        # ===========================
        # 3. 定义内部函数 (闭包)
        # ===========================

        # --- 函数 A: LM Step (找回了这个函数) ---
        def forward_step(lm_input, past_key_values):
            # 1. 构造 Mask
            att_mask = torch.ones(lm_input.shape[:2], device=device, dtype=torch.long)
            
            # 2. LM Forward
            lm_output = self.lm(
                inputs_embeds=lm_input, 
                attention_mask=att_mask,
                past_key_values=past_key_values, 
                use_cache=True, 
                encoder_hidden_states=None, encoder_attention_mask=None
            )
            
            h = lm_output.last_hidden_state
            new_past_key_values = lm_output.past_key_values

            # 3. Heads & Sampling
            h = self.lm_head(h) # 抛弃了采样
            # h_mu, h_log_sigma = torch.chunk(h, 2, dim=-1)
            # h_sigma = torch.exp(h_log_sigma.clamp(-20, 20))
            
            # if temperature > 1e-5:
            #     eps = torch.randn_like(h_mu)
            #     h = h_mu + h_sigma * eps * temperature
            # else:
            #     h = h_mu
                
            # 4. Project to DiT Dimension
            h_cond = self.lm_postnet(h)
            
            return h_cond, new_past_key_values

        # --- 函数 B: DiT Derivative (ODE Solver 需要) ---
        def forward_dit_step(x, cond, t, seq_cfg_w=(1.4, 3), timestep_annealing_w=(1.0, 0.0, 1.0)):
            e_ctx_inner = cond['e_ctx']
            h_inner = cond['h']

            if x.shape[0] != 3 * bsz:
                raise ValueError(
                    f"CFG expects a 3x batch, got {x.shape[0]} for batch {bsz}"
                )

            # Build genuinely different CFG branches without exposing raw DiT
            # latent-context tokens: full=(h,e_ctx), semantic-only=(h,null),
            # unconditional=(0,null).
            x = self.decoder_prenet(x)
            
            h_expanded = torch.cat(
                [h_inner, h_inner, torch.zeros_like(h_inner)], dim=0
            )
            h_adaln = self._h_to_adaln_condition(h_expanded)

            null_e_ctx = self._null_dit_history_embedding(
                bsz,
                dtype=e_ctx_inner.dtype,
                device=e_ctx_inner.device,
            )
            e_ctx_expanded = torch.cat(
                [e_ctx_inner, null_e_ctx, null_e_ctx],
                dim=0,
            )
            e_ctx_adaln = self._dit_history_to_adaln_condition(
                e_ctx_expanded
            )
            
            # Every decoder token belongs to the current patch.  The old token
            # type embedding is retained for checkpoint compatibility, but its
            # context class is no longer used.
            x_mask = torch.ones_like(x[..., 0]).long()
            ctx_mask = torch.zeros_like(x_mask)
            x = x + self.ctx_mask_embed(ctx_mask.long()).to(x.dtype)
            
            with torch.amp.autocast('cuda', dtype=torch.float32):
                t_embed = self.f5_time_embed(t).expand(x.shape[0], -1)
            adaln_condition = (
                t_embed
                + h_adaln.to(t_embed)
                + e_ctx_adaln.to(t_embed)
            )
            
            # DiT Forward
            pred = self.decoder(
                inputs_embeds=x,
                time_step=adaln_condition.to(x.dtype),
                attention_mask=x_mask,
            ).last_hidden_state
            
            pred = self.decoder_postnet(pred)
            
            # CFG
            cond_all, cond_semantic, uncond = pred.chunk(3)
            a, b, p = timestep_annealing_w
            gamma_t = a + b * torch.pow(1 - t, p)
            seq_cfg_w_t = [gamma_t * w for w in seq_cfg_w]
            
            grad = (
                uncond
                + seq_cfg_w_t[0] * (cond_semantic - uncond)
                + seq_cfg_w_t[1] * (cond_all - cond_semantic)
            )
            return grad

        # ===========================
        # 4. 主生成循环
        # ===========================
        iterator = range(T_aud)
        if use_tqdm:
            from tqdm import tqdm
            iterator = tqdm(iterator, desc='| Generating Spatial Audio')
            
        res_patches = []
        
        for step in iterator:
            # === Step A: 调用 forward_step (LM 推理) ===
            h, past_key_values = forward_step(lm_input, past_key_values)
            
            # === Step B: compress DiT latent-context history and generate ===
            history_token_mask = dit_history_available.expand(
                -1, patch_size
            )
            encoded_e_ctx = self._encode_dit_history_patch(
                dit_history_patch,
                history_token_mask,
            )
            null_e_ctx = self._null_dit_history_embedding(
                bsz,
                dtype=encoded_e_ctx.dtype,
                device=encoded_e_ctx.device,
            )
            e_ctx = torch.where(
                dit_history_available,
                encoded_e_ctx,
                null_e_ctx,
            )
            cond = {'e_ctx': e_ctx, 'h': h}
            
            t_schedule = torch.linspace(0, 1, timesteps + 1, device=device)
            t_schedule = 0.5 * (1 - torch.cos(torch.pi * t_schedule))
            
            if initial_noise is None:
                z_init = torch.randn(
                    [bsz, patch_size, self.config.out_channels], device=device
                )
            else:
                # odeint currently does not mutate its initial state, but clone
                # here so every ablation mode is isolated from implementation
                # changes in the solver.
                z_init = initial_noise[step].clone()
            
            traj = torchdiffeq.odeint(
                lambda t, x: forward_dit_step(
                    torch.cat([x] * 3), cond, t=t.unsqueeze(0), 
                    seq_cfg_w=seq_cfg_w, timestep_annealing_w=timestep_annealing_w
                ),
                z_init, 
                t_schedule, 
                atol=1e-4, rtol=1e-4, method="euler",
            )
            x_patch = traj[-1]
            res_patches.append(x_patch)
            
            # === Step C: 状态更新 ===
            if step < T_aud - 1:
                next_dit_history_patch = (
                    teacher_patches[:, step]
                    if dit_history_source == "teacher"
                    else x_patch
                )

                # Keep causal video context in the LM KV cache in both modes.
                next_vid_feat = x_vid_aligned[:, step+1 : step+2, :]
                if self.config.use_lm_audio_history:
                    lm_history_patch = (
                        teacher_patches[:, step]
                        if lm_history_source == "teacher"
                        else x_patch
                    )
                    h_patch, _ = self._encode_lm_history(
                        lm_history_patch,
                        torch.ones_like(lm_history_patch[..., 0]).long(),
                        inference=True,
                    )
                    lm_input = h_patch + next_vid_feat
                else:
                    # No teacher/generated audio reaches LM; DiT still has
                    # its independent bottlenecked latent-context feedback.
                    lm_input = next_vid_feat
                
                # 4. Update DiT latent-context history.  The source can still
                # be teacher-forced for diagnosis, but only its bottleneck
                # embedding is visible to the next DiT patch.
                if ctx_n_patches > 0:
                    dit_history_patch = next_dit_history_patch
                    dit_history_available = torch.ones_like(
                        dit_history_available
                    )
        
        res_lat = torch.cat(res_patches, dim=1)
        return res_lat, []
