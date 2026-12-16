"""Drop-in xformers.ops shim routing memory_efficient_attention to Intel XPU SDPA."""
from __future__ import annotations

import math
import types
import torch
import torch.nn as nn
import torch.nn.functional as F

__version__ = "0.0.29.arcb580"


class AttentionBias:
    pass


class LowerTriangularMask(AttentionBias):
    def make_local_attention(self, window_size: int):
        return self


class LowerTriangularFromBottomRightMask(AttentionBias):
    pass


class BlockDiagonalMask(AttentionBias):
    def make_causal(self):
        return BlockDiagonalCausalMask()


class BlockDiagonalCausalMask(LowerTriangularMask):
    pass


def memory_efficient_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_bias=None,
    p: float = 0.0,
    scale: float | None = None,
    op=None,
) -> torch.Tensor:
    squeezed_3d = query.ndim == 3
    if squeezed_3d:
        q = query.unsqueeze(2)
        k = key.unsqueeze(2)
        v = value.unsqueeze(2)
    else:
        q, k, v = query, key, value

    # (B, S, H, D) -> (B, H, S, D)
    qt = q.transpose(1, 2)
    kt = k.transpose(1, 2)
    vt = v.transpose(1, 2)

    hq, hk = qt.shape[1], kt.shape[1]
    if hq != hk:
        rep = hq // hk
        kt = kt.repeat_interleave(rep, dim=1)
        vt = vt.repeat_interleave(rep, dim=1)

    is_causal = isinstance(attn_bias, (LowerTriangularMask, LowerTriangularFromBottomRightMask, BlockDiagonalCausalMask))
    mask = attn_bias if isinstance(attn_bias, torch.Tensor) else None
    eff_scale = scale if scale is not None else (1.0 / math.sqrt(qt.shape[-1]))

    out = F.scaled_dot_product_attention(
        qt, kt, vt, attn_mask=mask, dropout_p=p, is_causal=is_causal, scale=eff_scale
    ).transpose(1, 2).contiguous()

    return out.squeeze(2) if squeezed_3d else out


def unbind(x: torch.Tensor, dim: int = 0):
    return torch.unbind(x, dim=dim)


class SwiGLU(nn.Module):
    def __init__(self, in_features: int, hidden_features: int, out_features: int | None = None, bias: bool = True):
        super().__init__()
        out_features = out_features or in_features
        self.w12 = nn.Linear(in_features, 2 * hidden_features, bias=bias)
        self.w3 = nn.Linear(hidden_features, out_features, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(x1) * x2)


def build_module_tree() -> dict[str, types.ModuleType]:
    root = types.ModuleType("xformers")
    ops = types.ModuleType("xformers.ops")
    fmha = types.ModuleType("xformers.ops.fmha")
    attn_bias = types.ModuleType("xformers.ops.fmha.attn_bias")

    root.__version__ = __version__
    for m, name, obj in (
        (attn_bias, "AttentionBias", AttentionBias),
        (attn_bias, "LowerTriangularMask", LowerTriangularMask),
        (attn_bias, "LowerTriangularFromBottomRightMask", LowerTriangularFromBottomRightMask),
        (attn_bias, "BlockDiagonalMask", BlockDiagonalMask),
        (attn_bias, "BlockDiagonalCausalMask", BlockDiagonalCausalMask),
    ):
        setattr(m, name, obj)
        setattr(fmha, name, obj)
        setattr(ops, name, obj)

    fmha.attn_bias = attn_bias
    fmha.memory_efficient_attention = memory_efficient_attention
    ops.fmha = fmha
    ops.memory_efficient_attention = memory_efficient_attention
    ops.unbind = unbind
    ops.SwiGLU = SwiGLU
    root.ops = ops

    return {
        "xformers": root,
        "xformers.ops": ops,
        "xformers.ops.fmha": fmha,
        "xformers.ops.fmha.attn_bias": attn_bias,
    }
