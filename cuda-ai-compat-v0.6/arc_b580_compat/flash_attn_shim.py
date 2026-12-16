"""Drop-in flash_attn shim routing FlashAttention calls to native XPU SDPA."""
from __future__ import annotations

import math
import types
import torch
import torch.nn.functional as F

__version__ = "2.7.4.arcb580"


def _sdpa_bshd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dropout_p: float = 0.0,
    softmax_scale: float | None = None,
    causal: bool = False,
    softcap: float = 0.0,
    alibi_slopes: torch.Tensor | None = None,
) -> torch.Tensor:
    # Input shape: (B, S, H, D) -> SDPA expects (B, H, S, D)
    qt = q.transpose(1, 2)
    kt = k.transpose(1, 2)
    vt = v.transpose(1, 2)

    hq = qt.shape[1]
    hk = kt.shape[1]
    use_gqa_kw = False
    if hq != hk:
        rep = hq // hk
        if hq % hk != 0:
            raise ValueError(f"Num Q heads ({hq}) must be divisible by KV heads ({hk})")
        kt = kt.repeat_interleave(rep, dim=1)
        vt = vt.repeat_interleave(rep, dim=1)

    scale = softmax_scale if softmax_scale is not None else (1.0 / math.sqrt(qt.shape[-1]))

    if softcap and softcap > 0.0 or alibi_slopes is not None:
        scores = torch.matmul(qt, kt.transpose(-2, -1)) * scale
        if softcap and softcap > 0.0:
            scores = torch.tanh(scores / softcap) * softcap
        if alibi_slopes is not None:
            sq, sk = qt.shape[-2], kt.shape[-2]
            pos = torch.arange(sk, device=qt.device, dtype=scores.dtype) - torch.arange(
                sq, device=qt.device, dtype=scores.dtype
            ).unsqueeze(-1)
            scores = scores + alibi_slopes.view(1, hq, 1, 1).to(scores.dtype) * pos.unsqueeze(0).unsqueeze(0)
        if causal:
            sq, sk = qt.shape[-2], kt.shape[-2]
            mask = torch.triu(torch.ones((sq, sk), device=qt.device, dtype=torch.bool), diagonal=1 + (sk - sq))
            scores = scores.masked_fill(mask, float("-inf"))
        probs = torch.softmax(scores, dim=-1, dtype=torch.float32).to(qt.dtype)
        if dropout_p > 0.0:
            probs = F.dropout(probs, p=dropout_p, training=True)
        out = torch.matmul(probs, vt)
        return out.transpose(1, 2).contiguous()

    kwargs = {"attn_mask": None, "dropout_p": dropout_p, "is_causal": causal, "scale": scale}
    if use_gqa_kw:
        kwargs["enable_gqa"] = True
    out = F.scaled_dot_product_attention(qt, kt, vt, **kwargs)
    return out.transpose(1, 2).contiguous()


def flash_attn_func(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dropout_p: float = 0.0,
    softmax_scale: float | None = None,
    causal: bool = False,
    window_size=(-1, -1),
    softcap: float = 0.0,
    alibi_slopes=None,
    deterministic: bool = False,
    return_attn_probs: bool = False,
):
    out = _sdpa_bshd(
        q,
        k,
        v,
        dropout_p=dropout_p,
        softmax_scale=softmax_scale,
        causal=causal,
        softcap=softcap,
        alibi_slopes=alibi_slopes,
    )
    if return_attn_probs:
        return out, None, None
    return out


def flash_attn_qkvpacked_func(
    qkv: torch.Tensor,
    dropout_p: float = 0.0,
    softmax_scale: float | None = None,
    causal: bool = False,
    window_size=(-1, -1),
    softcap: float = 0.0,
    alibi_slopes=None,
    deterministic: bool = False,
    return_attn_probs: bool = False,
):
    q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
    return flash_attn_func(
        q, k, v,
        dropout_p=dropout_p,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size=window_size,
        softcap=softcap,
        alibi_slopes=alibi_slopes,
        deterministic=deterministic,
        return_attn_probs=return_attn_probs,
    )


def flash_attn_kvpacked_func(
    q: torch.Tensor,
    kv: torch.Tensor,
    dropout_p: float = 0.0,
    softmax_scale: float | None = None,
    causal: bool = False,
    window_size=(-1, -1),
    softcap: float = 0.0,
    alibi_slopes=None,
    deterministic: bool = False,
    return_attn_probs: bool = False,
):
    k, v = kv[:, :, 0], kv[:, :, 1]
    return flash_attn_func(
        q, k, v,
        dropout_p=dropout_p,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size=window_size,
        softcap=softcap,
        alibi_slopes=alibi_slopes,
        deterministic=deterministic,
        return_attn_probs=return_attn_probs,
    )


def flash_attn_varlen_func(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    dropout_p: float = 0.0,
    softmax_scale: float | None = None,
    causal: bool = False,
    window_size=(-1, -1),
    softcap: float = 0.0,
    alibi_slopes=None,
    deterministic: bool = False,
    return_attn_probs: bool = False,
):
    cq = cu_seqlens_q.tolist()
    ck = cu_seqlens_k.tolist()
    outs = []
    for i in range(len(cq) - 1):
        qs, qe = cq[i], cq[i + 1]
        ks, ke = ck[i], ck[i + 1]
        if qe == qs:
            continue
        qi = q[qs:qe].unsqueeze(0)
        ki = k[ks:ke].unsqueeze(0)
        vi = v[ks:ke].unsqueeze(0)
        oi = _sdpa_bshd(
            qi, ki, vi,
            dropout_p=dropout_p,
            softmax_scale=softmax_scale,
            causal=causal,
            softcap=softcap,
            alibi_slopes=alibi_slopes,
        ).squeeze(0)
        outs.append(oi)
    res = torch.cat(outs, dim=0) if outs else q.new_empty(q.shape)
    if return_attn_probs:
        return res, None, None
    return res


def flash_attn_with_kvcache(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k: torch.Tensor | None = None,
    v: torch.Tensor | None = None,
    cache_seqlens: torch.Tensor | int | None = None,
    softmax_scale: float | None = None,
    causal: bool = False,
    window_size=(-1, -1),
    softcap: float = 0.0,
    alibi_slopes=None,
    num_splits: int = 0,
):
    bsz = q.shape[0]
    if k is not None and v is not None:
        if cache_seqlens is None:
            k_cache[:, : k.shape[1]].copy_(k)
            v_cache[:, : v.shape[1]].copy_(v)
            k_use = k_cache[:, : k.shape[1]]
            v_use = v_cache[:, : v.shape[1]]
        else:
            seqlens = [int(cache_seqlens)] * bsz if isinstance(cache_seqlens, int) else cache_seqlens.tolist()
            outs = []
            for bi, pos in enumerate(seqlens):
                end = pos + k.shape[1]
                k_cache[bi, pos:end].copy_(k[bi])
                v_cache[bi, pos:end].copy_(v[bi])
                outs.append(
                    _sdpa_bshd(
                        q[bi : bi + 1],
                        k_cache[bi : bi + 1, :end],
                        v_cache[bi : bi + 1, :end],
                        softmax_scale=softmax_scale,
                        causal=causal,
                        softcap=softcap,
                        alibi_slopes=alibi_slopes,
                    )
                )
            return torch.cat(outs, dim=0)
    else:
        k_use, v_use = k_cache, v_cache
    return _sdpa_bshd(
        q, k_use, v_use, softmax_scale=softmax_scale, causal=causal, softcap=softcap, alibi_slopes=alibi_slopes
    )


def build_module_tree() -> dict[str, types.ModuleType]:
    root = types.ModuleType("flash_attn")
    iface = types.ModuleType("flash_attn.flash_attn_interface")

    exports = {
        "__version__": __version__,
        "flash_attn_func": flash_attn_func,
        "flash_attn_qkvpacked_func": flash_attn_qkvpacked_func,
        "flash_attn_kvpacked_func": flash_attn_kvpacked_func,
        "flash_attn_varlen_func": flash_attn_varlen_func,
        "flash_attn_with_kvcache": flash_attn_with_kvcache,
    }
    for mod in (root, iface):
        for k, v in exports.items():
            setattr(mod, k, v)
    root.flash_attn_interface = iface
    return {
        "flash_attn": root,
        "flash_attn.flash_attn_interface": iface,
    }
