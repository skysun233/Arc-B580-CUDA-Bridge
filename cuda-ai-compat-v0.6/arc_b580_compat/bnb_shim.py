"""Pure-PyTorch Intel XPU bitsandbytes shim (NF4/FP4 4-bit QLoRA, INT8 Linear, 8-bit Optimizer)."""
from __future__ import annotations

import math
import types
from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F

__version__ = "0.45.5.arcb580"

# Standard QLoRA NF4 quantization levels (Dettmers et al., 2023)
_NF4_LEVELS = (
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
)

# 4-bit FP4 (E2M1) normalized levels
_FP4_LEVELS = (
    0.0,
    0.0625,
    0.125,
    0.25,
    0.375,
    0.5,
    0.75,
    1.0,
    -0.0,
    -0.0625,
    -0.125,
    -0.25,
    -0.375,
    -0.5,
    -0.75,
    -1.0,
)

_LUT_CACHE: dict[tuple[str, str], torch.Tensor] = {}


def _get_lut(quant_type: str, device: torch.device) -> torch.Tensor:
    qtype = "nf4" if str(quant_type).lower() != "fp4" else "fp4"
    key = (qtype, str(device))
    t = _LUT_CACHE.get(key)
    if t is None or t.device != device:
        levels = _NF4_LEVELS if qtype == "nf4" else _FP4_LEVELS
        t = torch.tensor(levels, dtype=torch.float32, device=device)
        _LUT_CACHE[key] = t
    return t


@dataclass
class QuantState:
    absmax: torch.Tensor
    shape: tuple[int, ...]
    dtype: torch.dtype
    blocksize: int = 64
    quant_type: str = "nf4"
    code: torch.Tensor | None = None
    offset: torch.Tensor | None = None
    state2: "QuantState | None" = None

    def to(self, device):
        self.absmax = self.absmax.to(device)
        if self.code is not None:
            self.code = self.code.to(device)
        if self.offset is not None:
            self.offset = self.offset.to(device)
        return self

    def as_dict(self, packed: bool = False) -> dict:
        return {
            "absmax": self.absmax,
            "shape": self.shape,
            "dtype": self.dtype,
            "blocksize": self.blocksize,
            "quant_type": self.quant_type,
        }


def quantize_4bit(
    A: torch.Tensor,
    absmax: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    blocksize: int = 64,
    compress_statistics: bool = False,
    quant_type: str = "nf4",
    quant_storage: torch.dtype = torch.uint8,
) -> tuple[torch.Tensor, QuantState]:
    del absmax, compress_statistics, quant_storage
    orig_shape = tuple(A.shape)
    orig_dtype = A.dtype
    flat = A.detach().reshape(-1).float()
    numel = flat.numel()
    pad = (-numel) % blocksize
    if pad:
        flat = F.pad(flat, (0, pad))
    blocks = flat.view(-1, blocksize)
    b_absmax = blocks.abs().amax(dim=-1).clamp(min=1e-8)
    normed = blocks / b_absmax.unsqueeze(-1)

    lut = _get_lut(quant_type, A.device)
    idx = (normed.unsqueeze(-1) - lut.view(1, 1, 16)).abs().argmin(dim=-1).to(torch.uint8).reshape(-1)
    if idx.numel() % 2 != 0:
        idx = F.pad(idx, (0, 1))
    packed = ((idx[0::2] << 4) | idx[1::2]).view(-1, 1)
    if out is not None and out.shape == packed.shape and out.dtype == torch.uint8:
        out.copy_(packed)
        packed = out

    qstate = QuantState(
        absmax=b_absmax.to(torch.float16),
        shape=orig_shape,
        dtype=orig_dtype,
        blocksize=blocksize,
        quant_type=quant_type,
        code=lut,
    )
    return packed, qstate


def dequantize_4bit(
    A: torch.Tensor,
    quant_state: QuantState | None = None,
    absmax: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    blocksize: int = 64,
    quant_type: str = "nf4",
) -> torch.Tensor:
    if quant_state is None:
        raise ValueError("quant_state is required for dequantize_4bit")
    shape = quant_state.shape
    dtype = quant_state.dtype
    bs = quant_state.blocksize or blocksize
    qtype = quant_state.quant_type or quant_type
    b_absmax = quant_state.absmax if absmax is None else absmax

    p = A.reshape(-1)
    hi = (p >> 4) & 0x0F
    lo = p & 0x0F
    idx = torch.stack((hi, lo), dim=1).reshape(-1)

    numel = 1
    for d in shape:
        numel *= d
    nblocks = (numel + bs - 1) // bs
    padded_numel = nblocks * bs
    idx = idx[:padded_numel].long()

    lut = _get_lut(qtype, A.device)
    vals = lut[idx].view(nblocks, bs) * b_absmax.to(A.device).float().unsqueeze(-1)
    res = vals.reshape(-1)[:numel].view(shape).to(dtype)
    if out is not None:
        out.copy_(res)
        return out
    return res


def matmul_4bit(A: torch.Tensor, B: torch.Tensor, quant_state: QuantState, bias: torch.Tensor | None = None) -> torch.Tensor:
    w = dequantize_4bit(B, quant_state=quant_state).to(A.dtype)
    return F.linear(A, w, bias)


class Params4bit(nn.Parameter):
    def __new__(
        cls,
        data: torch.Tensor | None = None,
        requires_grad: bool = False,
        quant_state: QuantState | None = None,
        blocksize: int = 64,
        compress_statistics: bool = True,
        quant_type: str = "nf4",
        quant_storage: torch.dtype = torch.uint8,
        module=None,
        bnb_quantized: bool = False,
    ):
        if data is None:
            data = torch.empty(0)
        obj = torch.Tensor._make_subclass(cls, data, require_grad=False)
        obj.quant_state = quant_state
        obj.blocksize = blocksize
        obj.compress_statistics = compress_statistics
        obj.quant_type = quant_type
        obj.quant_storage = quant_storage
        obj.module = module
        obj.bnb_quantized = bnb_quantized or (quant_state is not None)
        return obj

    def _quantize(self, device: torch.device):
        if self.bnb_quantized and self.quant_state is not None:
            self.quant_state.to(device)
            return self
        packed, qstate = quantize_4bit(
            self.data.to(device),
            blocksize=self.blocksize,
            compress_statistics=self.compress_statistics,
            quant_type=self.quant_type,
            quant_storage=self.quant_storage,
        )
        new_p = Params4bit(
            packed,
            requires_grad=False,
            quant_state=qstate,
            blocksize=self.blocksize,
            compress_statistics=self.compress_statistics,
            quant_type=self.quant_type,
            quant_storage=self.quant_storage,
            module=self.module,
            bnb_quantized=True,
        )
        return new_p

    def to(self, *args, **kwargs):
        # Preserve Params4bit wrapper and auto-quantize onto GPU device.
        dev = None
        if args and isinstance(args[0], (str, torch.device)):
            dev = torch.device("xpu:0" if str(args[0]).startswith("cuda") else args[0])
        elif "device" in kwargs and kwargs["device"] is not None:
            raw = kwargs["device"]
            dev = torch.device("xpu:0" if str(raw).startswith("cuda") else raw)
        if dev is not None and dev.type != "cpu":
            return self._quantize(dev)
        moved = super().to(*args, **kwargs)
        return Params4bit(
            moved,
            requires_grad=False,
            quant_state=self.quant_state,
            blocksize=self.blocksize,
            compress_statistics=self.compress_statistics,
            quant_type=self.quant_type,
            quant_storage=self.quant_storage,
            module=self.module,
            bnb_quantized=self.bnb_quantized,
        )

    def cuda(self, device=None, non_blocking=False):
        del non_blocking
        idx = 0 if device is None else (device.index if isinstance(device, torch.device) and device.index is not None else int(device))
        return self._quantize(torch.device(f"xpu:{idx}"))


class Linear4bit(nn.Linear):
    """4-bit NF4/FP4 Linear layer storing packed nibbles on B580 XPU."""

    def __init__(
        self,
        input_features: int,
        output_features: int,
        bias: bool = True,
        compute_dtype=None,
        compress_statistics: bool = True,
        quant_type: str = "nf4",
        quant_storage: torch.dtype = torch.uint8,
        device=None,
    ):
        super().__init__(input_features, output_features, bias=bias, device=device)
        self.compute_dtype = compute_dtype
        self.quant_type = quant_type
        self.weight = Params4bit(
            self.weight.data,
            requires_grad=False,
            blocksize=64,
            compress_statistics=compress_statistics,
            quant_type=quant_type,
            quant_storage=quant_storage,
            module=self,
        )

    def _apply(self, fn, recurse: bool = True):
        # First let Linear4bit children apply, then keep weight quantized on target non-CPU device.
        if self.bias is not None:
            self.bias = nn.Parameter(fn(self.bias.data), requires_grad=self.bias.requires_grad)
        sample = fn(torch.empty(0, device=self.weight.device))
        target_dev = sample.device
        if target_dev.type != "cpu":
            self.weight = self.weight._quantize(target_dev)
        else:
            self.weight.data = fn(self.weight.data)
            if self.weight.quant_state is not None:
                self.weight.quant_state.to(target_dev)
        return self

    def quantized_nbytes(self) -> int:
        n = self.weight.numel() * self.weight.element_size()
        if getattr(self.weight, "quant_state", None) is not None:
            am = self.weight.quant_state.absmax
            n += am.numel() * am.element_size()
        return int(n)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not getattr(self.weight, "bnb_quantized", False) or self.weight.quant_state is None:
            self.weight = self.weight._quantize(x.device)
        cdtype = self.compute_dtype or x.dtype
        bias = self.bias.to(cdtype) if self.bias is not None else None
        out = matmul_4bit(x.to(cdtype), self.weight, self.weight.quant_state, bias=bias)
        return out.to(x.dtype)


class LinearNF4(Linear4bit):
    def __init__(self, input_features: int, output_features: int, bias: bool = True, **kwargs):
        kwargs["quant_type"] = "nf4"
        super().__init__(input_features, output_features, bias=bias, **kwargs)


class LinearFP4(Linear4bit):
    def __init__(self, input_features: int, output_features: int, bias: bool = True, **kwargs):
        kwargs["quant_type"] = "fp4"
        super().__init__(input_features, output_features, bias=bias, **kwargs)


class Int8Params(nn.Parameter):
    def __new__(cls, data=None, requires_grad: bool = False, has_fp16_weights: bool = False, **kwargs):
        del kwargs
        if data is None:
            data = torch.empty(0)
        obj = torch.Tensor._make_subclass(cls, data, require_grad=False)
        obj.has_fp16_weights = has_fp16_weights
        obj.CB = None
        obj.SCB = None
        return obj


class Linear8bitLt(nn.Linear):
    """Per-row INT8 quantized Linear layer on B580 XPU."""

    def __init__(
        self,
        input_features: int,
        output_features: int,
        bias: bool = True,
        has_fp16_weights: bool = True,
        memory_efficient_backward: bool = False,
        threshold: float = 0.0,
        index=None,
        device=None,
    ):
        del memory_efficient_backward, threshold, index
        super().__init__(input_features, output_features, bias=bias, device=device)
        self.has_fp16_weights = has_fp16_weights
        self.weight = Int8Params(self.weight.data, requires_grad=False, has_fp16_weights=has_fp16_weights)

    def _quantize_int8(self, device: torch.device):
        if self.weight.CB is not None and self.weight.SCB is not None:
            self.weight.CB = self.weight.CB.to(device)
            self.weight.SCB = self.weight.SCB.to(device)
            return
        wf = self.weight.data.to(device).float()
        scales = (wf.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-8)
        q = torch.clamp(torch.round(wf / scales), -127, 127).to(torch.int8)
        self.weight = Int8Params(q, requires_grad=False, has_fp16_weights=self.has_fp16_weights)
        self.weight.CB = q
        self.weight.SCB = scales.squeeze(-1)

    def _apply(self, fn, recurse: bool = True):
        if self.bias is not None:
            self.bias = nn.Parameter(fn(self.bias.data), requires_grad=self.bias.requires_grad)
        sample = fn(torch.empty(0, device=self.weight.device))
        target_dev = sample.device
        if target_dev.type != "cpu":
            self._quantize_int8(target_dev)
        else:
            self.weight.data = fn(self.weight.data)
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.weight.CB is None or self.weight.SCB is None:
            self._quantize_int8(x.device)
        w = (self.weight.CB.to(x.dtype) * self.weight.SCB.to(x.dtype).unsqueeze(-1))
        bias = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, w, bias)


class _OptimCompatMixin:
    _BNB_EXTRA_KWARGS = (
        "optim_bits",
        "args",
        "min_8bit_size",
        "percentile_clipping",
        "block_wise",
        "is_paged",
    )

    @classmethod
    def _clean_kwargs(cls, kwargs: dict) -> dict:
        clean = dict(kwargs)
        for k in cls._BNB_EXTRA_KWARGS:
            clean.pop(k, None)
        return clean


class AdamW8bit(_OptimCompatMixin, torch.optim.AdamW):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-2, amsgrad=False, **kwargs):
        super().__init__(params, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, amsgrad=amsgrad, **self._clean_kwargs(kwargs))


class PagedAdamW8bit(AdamW8bit):
    pass


class AdamW32bit(AdamW8bit):
    pass


class PagedAdamW32bit(AdamW8bit):
    pass


class Adam8bit(_OptimCompatMixin, torch.optim.Adam):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, amsgrad=False, **kwargs):
        super().__init__(params, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, amsgrad=amsgrad, **self._clean_kwargs(kwargs))


class PagedAdam8bit(Adam8bit):
    pass


class Adam32bit(Adam8bit):
    pass


class GlobalOptimManager:
    _instance = None

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def register_parameters(self, params):
        return None

    def override_config(self, key_or_params, key=None, value=None, **kwargs):
        return None


def build_module_tree() -> dict[str, types.ModuleType]:
    root = types.ModuleType("bitsandbytes")
    nn_mod = types.ModuleType("bitsandbytes.nn")
    nn_modules = types.ModuleType("bitsandbytes.nn.modules")
    optim_mod = types.ModuleType("bitsandbytes.optim")
    func_mod = types.ModuleType("bitsandbytes.functional")

    root.__version__ = __version__

    for target in (func_mod, root):
        target.QuantState = QuantState
        target.quantize_4bit = quantize_4bit
        target.dequantize_4bit = dequantize_4bit
        target.matmul_4bit = matmul_4bit

    for target in (nn_mod, nn_modules):
        target.Params4bit = Params4bit
        target.Linear4bit = Linear4bit
        target.LinearNF4 = LinearNF4
        target.LinearFP4 = LinearFP4
        target.Int8Params = Int8Params
        target.Linear8bitLt = Linear8bitLt

    for k, v in (
        ("AdamW8bit", AdamW8bit),
        ("PagedAdamW8bit", PagedAdamW8bit),
        ("AdamW32bit", AdamW32bit),
        ("PagedAdamW32bit", PagedAdamW32bit),
        ("Adam8bit", Adam8bit),
        ("PagedAdam8bit", PagedAdam8bit),
        ("Adam32bit", Adam32bit),
        ("GlobalOptimManager", GlobalOptimManager),
    ):
        setattr(optim_mod, k, v)

    root.nn = nn_mod
    nn_mod.modules = nn_modules
    root.optim = optim_mod
    root.functional = func_mod

    return {
        "bitsandbytes": root,
        "bitsandbytes.nn": nn_mod,
        "bitsandbytes.nn.modules": nn_modules,
        "bitsandbytes.optim": optim_mod,
        "bitsandbytes.functional": func_mod,
    }
