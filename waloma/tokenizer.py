"""Channel -> patch-token conversion used by WALoMA v1.

Vectorised equivalent of ``patch_maker`` in ``downstream/utils.py``: real and
imaginary parts are interleaved along the subcarrier axis, the grid is
zero-padded to a multiple of the patch size, and non-overlapping
``patch_rows x patch_cols`` patches are flattened in row-major order.
No [CLS] token is added.

The checkpoint was pretrained with 4x4 patches. The downstream results in the
paper tokenize with 1x16 patches; the interpolatable 2D positional encoding
re-grids the learned tables to whatever patch grid the input produces.
"""
from __future__ import annotations

import math
from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F


def patchify(channels, patch_rows: int = 1, patch_cols: int = 16) -> Tuple[torch.Tensor, Tuple[int, int]]:
    """Convert complex channels to patch tokens.

    Args:
        channels: complex array/tensor of shape (B, N_ant, N_sub).
        patch_rows: patch height along the antenna axis.
        patch_cols: patch width along the subcarrier axis.

    Returns:
        tokens: float32 tensor (B, P, 2 * patch_rows * patch_cols).
        grid: (n_ant_patches, n_sub_patches) with P = n_ant_patches * n_sub_patches.
            Pass these as ``N_ant_batch`` / ``N_sub_batch`` to the model.
    """
    h = torch.as_tensor(np.asarray(channels)) if not torch.is_tensor(channels) else channels
    if not torch.is_complex(h):
        raise TypeError("channels must be complex-valued with shape (B, N_ant, N_sub)")
    b, n_ant, n_sub = h.shape

    n_ant_p = math.ceil(n_ant / patch_rows)
    n_sub_p = math.ceil(n_sub / patch_cols)

    # interleave re/im along the subcarrier axis: (B, N_ant, 2*N_sub)
    x = torch.stack((h.real, h.imag), dim=-1).reshape(b, n_ant, 2 * n_sub).float()
    x = F.pad(x, (0, 2 * (n_sub_p * patch_cols - n_sub), 0, n_ant_p * patch_rows - n_ant))

    x = x.reshape(b, n_ant_p, patch_rows, n_sub_p, 2 * patch_cols)
    x = x.permute(0, 1, 3, 2, 4).reshape(b, n_ant_p * n_sub_p, 2 * patch_rows * patch_cols)
    return x, (n_ant_p, n_sub_p)
