"""WALoMA v1: a multitask wireless foundation model (masked autoencoder encoder)."""
from __future__ import annotations

from pathlib import Path

import torch

from .pretrained_model import WiMAE, lwm
from .tokenizer import patchify

__all__ = ["WiMAE", "lwm", "patchify", "CONFIG", "build_model", "load_pretrained"]

# Architecture of the released checkpoint (md5 6e71954a6ee5d603b34e6234f1044694).
CONFIG = dict(
    N_ant=32,            # max antenna-patch grid of the learned 2D PE table
    N_sub=16,            # max subcarrier-patch grid of the learned 2D PE table
    element_length=32,   # 16 complex values per patch -> 32 real inputs
    d_model=64,
    encoder_layers=12,
    decoder_layers=4,
    n_heads_enc=8,
    n_heads_dec=4,
    dropout=0.1,
    mask_ratio=0.75,
    pos_encoding_type="2d",
)

_ROOT = Path(__file__).resolve().parent.parent
# GitHub layout keeps weights in checkpoints/; the Hugging Face repo keeps them at the root.
_DEFAULT_CKPT = next((p for p in (_ROOT / "checkpoints" / "model_checkpoint.pth",
                                  _ROOT / "model.safetensors",
                                  _ROOT / "model_checkpoint.pth") if p.exists()),
                     _ROOT / "checkpoints" / "model_checkpoint.pth")


def build_model(**overrides) -> WiMAE:
    return WiMAE(**{**CONFIG, **overrides})


def load_pretrained(path: str | Path | None = None, device: str | torch.device = "cpu") -> WiMAE:
    """Build the model and load the released weights (``.pth`` or ``.safetensors``)."""
    path = Path(path) if path is not None else _DEFAULT_CKPT
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file
        state = load_file(str(path), device="cpu")
    else:
        state = torch.load(path, map_location="cpu", weights_only=True)
    state = {k.replace("module.", ""): v for k, v in state.items()}
    model = build_model()
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()
