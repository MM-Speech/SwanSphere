"""DPO checkpoint factory for inference with the v9 SVAC input path."""
from modules.tts.ditar.build_model_v9 import build_model_args_v9
from modules.tts.ditar.ditar_v8_dpo import DiTARModel as V8DPOModel
from modules.tts.ditar.ditar_v9 import DiTARModel as V9Model, ModelArgs


class DiTARModel(V8DPOModel, V9Model):
    """Accept raw SVAC grids in rollout, candidate scoring and normal inference.

    MRO is V8DPOModel -> V9Model -> V8Model: the existing rollout reaches
    V9Model.inference and projects once. Scoring projects separately inside
    each model's microbatch/checkpoint, so policy and reference never share a
    trainable condition or an autograd graph.
    """


def build_model_args_v9_dpo(hparams):
    """Reuse the native v9 parameter layout without weakening its SFT guard."""
    if not hparams.get("ditar_dpo_enabled", False):
        raise ValueError("The isolated v9 DPO builder requires ditar_dpo_enabled=true")
    # The original builder explicitly rejects DPO. Only this independent
    # adapter clears that routing flag on a copy; the caller remains unchanged.
    config = build_model_args_v9(dict(hparams, ditar_dpo_enabled=False))
    if config.use_caption_encoder:
        raise ValueError("SVAC v9 DPO requires video conditioning, not captions")
    return config


def build_ditar_v9_dpo(hparams):
    """Construct only; policy/reference checkpoint loading belongs to the task."""
    return DiTARModel(build_model_args_v9_dpo(hparams))
