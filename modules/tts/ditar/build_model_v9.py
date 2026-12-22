"""Isolated v9 factory: preserve the v8 SFT mapping without changing its builder."""

from modules.tts.ditar.audio_semantic_encoder import (
    default_audio_semantic_embedding_dim,
    normalize_audio_semantic_encoder,
)
from modules.tts.ditar.ditar_v9 import DiTARModel, ModelArgs


def build_model_args_v9(hparams):
    """Match DiTARBuildModelMixinS.build_ditar's model_ver=8 audio settings.

    The only altered inherited field is video_input_dim, now one projected
    SVAC stream. Explicitly retain the original builder defaults, including
    fields that are not read from YAML by the v8 factory.
    """
    if int(hparams.get("model_ver", 9)) != 9:
        raise ValueError("The isolated v9 builder requires model_ver=9")
    if hparams.get("ditar_dpo_enabled", False):
        raise ValueError("DiTAR v9 is the ordinary v8 SFT path, not a DPO model")
    config = ModelArgs()
    config.in_channels = config.out_channels = hparams["latent_dim"]
    config.video_input_dim = hparams.get("video_input_dim", 512)
    config.do_checkpoint = hparams.get("gradient_checkpointing", False)
    config.use_caption_encoder = bool(hparams.get("use_caption_encoder", False))
    config.patch_size = hparams.get("ditar_patch_size", 4)
    config.use_lm_audio_history = hparams.get("use_lm_audio_history", True)
    config.latent_frame_rate = float(hparams.get("latent_frame_rate", 21.5))
    config.video_frame_rate = float(hparams.get("video_frame_rate", 4.0))
    config.ctx_n_patches = hparams.get("ditar_ctx_n_patches", 1)
    config.dit_history_embedding_dim = hparams.get("dit_history_embedding_dim", 64)
    config.dit_history_dropout_prob = hparams.get("dit_history_dropout_prob", 0.3)
    config.training_patch_keep_ratio = hparams.get("training_patch_keep_ratio", -1.0)
    config.focal_loss_alpha = hparams.get("stop_loss_alpha", 0.99)
    config.focal_loss_gamma = hparams.get("stop_loss_gamma", 1.5)
    config.cfg_unconditional_dropout = hparams.get("cfg_unconditional_dropout", 0.15)
    config.dit_ctx_corrupt_prob = hparams.get("dit_ctx_corrupt_prob", 0.5)
    config.dit_ctx_noise_ratio_min = hparams.get("dit_ctx_noise_ratio_min", 0.0)
    config.dit_ctx_noise_ratio_max = hparams.get("dit_ctx_noise_ratio_max", 0.25)
    config.dit_ctx_noise_warmup_steps = hparams.get("dit_ctx_noise_warmup_steps", 5000)
    config.use_audio_semantic_supervision = hparams.get("use_audio_semantic_supervision", False)
    config.audio_semantic_encoder = normalize_audio_semantic_encoder(
        hparams.get("audio_semantic_encoder", "m2d_clap"),
    )
    config.audio_semantic_embedding_dim = int(hparams.get(
        "audio_semantic_embedding_dim",
        default_audio_semantic_embedding_dim(config.audio_semantic_encoder),
    ))
    config.use_lm_history_bottleneck = hparams.get("use_lm_history_bottleneck", True)
    config.lm_history_bottleneck_dim = hparams.get("lm_history_bottleneck_dim", 16)
    config.lm_history_noise_prob = hparams.get("lm_history_noise_prob", 0.5)
    config.lm_history_noise_gamma_min = hparams.get("lm_history_noise_gamma_min", 0.0)
    config.lm_history_noise_gamma_max = hparams.get("lm_history_noise_gamma_max", 0.5)
    config.lm_history_noise_infer_gamma = hparams.get("lm_history_noise_infer_gamma", 0.15)
    for key in (
        "svac_vid_input_dim", "svac_vid_hidden_dim", "svac_embed_dim",
        "svac_projector_frozen", "svac_l2_normalize", "svac_video_frames",
    ):
        setattr(config, key, hparams.get(key, getattr(config, key)))
    return config


def build_ditar_v9(hparams):
    """Construct only; loading a fresh source or a v9 checkpoint is caller-owned."""
    return DiTARModel(build_model_args_v9(hparams))
