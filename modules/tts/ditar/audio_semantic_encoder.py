"""Configuration names; no training-time audio teacher is loaded."""


SUPPORTED_AUDIO_SEMANTIC_ENCODERS = ("m2d_clap", "atst_frame")


def normalize_audio_semantic_encoder(name: str) -> str:
    """Return the canonical encoder name used by configs and checkpoints."""
    name = str(name).strip().lower().replace("-", "_")
    aliases = {
        "m2d": "m2d_clap",
        "m2dclap": "m2d_clap",
        "atst": "atst_frame",
        "atstframe": "atst_frame",
    }
    name = aliases.get(name, name)
    if name not in SUPPORTED_AUDIO_SEMANTIC_ENCODERS:
        raise ValueError(
            f"Unsupported audio_semantic_encoder={name!r}; expected one of "
            f"{SUPPORTED_AUDIO_SEMANTIC_ENCODERS}"
        )
    return name


def default_audio_semantic_embedding_dim(name: str) -> int:
    """Default output dimension for the supported official base checkpoints."""
    name = normalize_audio_semantic_encoder(name)
    if name == "m2d_clap":
        # Official M2D-CLAP p16x16 convention: five frequency patches are
        # concatenated, rather than averaged: 5 * 768 = 3840.
        return 3840
    # ATST-Frame base, using the last block only.
    return 768
