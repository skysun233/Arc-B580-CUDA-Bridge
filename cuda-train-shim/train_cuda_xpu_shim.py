"""Zero-code-change CUDA -> Intel XPU training shim for PyTorch on Arc B580."""
from __future__ import annotations

import os
import sys
from contextlib import contextmanager
from functools import wraps

_INSTALLED = False


def _map_device(dev):
    import torch

    if dev is None:
        return None
    if isinstance(dev, int):
        cnt = max(1, torch.xpu.device_count())
        return torch.device(f"xpu:{min(max(dev, 0), cnt - 1)}")
    if isinstance(dev, str):
        s = dev.strip().lower()
        if s == "cuda":
            return torch.device("xpu:0")
        if s.startswith("cuda:"):
            suffix = s.split(":", 1)[1]
            idx = int(suffix) if suffix.isdigit() else 0
            cnt = max(1, torch.xpu.device_count())
            return torch.device(f"xpu:{min(max(idx, 0), cnt - 1)}")
        return dev
    if isinstance(dev, torch.device) and dev.type == "cuda":
        idx = 0 if dev.index is None else int(dev.index)
        cnt = max(1, torch.xpu.device_count())
        return torch.device(f"xpu:{min(max(idx, 0), cnt - 1)}")
    return dev


def _is_cuda_arg(dev) -> bool:
    import torch

    if isinstance(dev, str):
        s = dev.strip().lower()
        return s == "cuda" or s.startswith("cuda:")
    if isinstance(dev, torch.device):
        return dev.type == "cuda"
    return False


class _SafeBackendAttrs:
    def __init__(self, **defaults):
        for k, v in defaults.items():
            setattr(self, k, v)

    def __getattr__(self, _name):
        return False


def install(quiet: bool | None = None) -> bool:
    global _INSTALLED
    if _INSTALLED:
        return True

    import torch

    if torch.cuda.is_available() or not torch.xpu.is_available():
        return False

    if quiet is None:
        quiet = os.environ.get("ARC_CUDA_TRAIN_SHIM_QUIET", "0") == "1"

    _orig_tensor_to = torch.Tensor.to
    _orig_module_to = torch.nn.Module.to
    _orig_generator = torch.Generator
    _orig_amp_autocast = torch.amp.autocast
    _orig_amp_grad_scaler = torch.amp.GradScaler

    # 1. Core torch.cuda API -> torch.xpu
    torch.cuda.is_available = lambda: True
    torch.cuda.device_count = torch.xpu.device_count
    torch.cuda.current_device = torch.xpu.current_device
    torch.cuda.set_device = lambda dev: torch.xpu.set_device(_map_device(dev))
    torch.cuda.get_device_name = lambda device=None: torch.xpu.get_device_name(
        0 if device is None else (_map_device(device).index if hasattr(_map_device(device), "index") else device)
    )
    torch.cuda.get_device_properties = lambda device=0: torch.xpu.get_device_properties(
        0 if device is None else (_map_device(device).index if hasattr(_map_device(device), "index") else device)
    )
    torch.cuda.get_device_capability = lambda device=None: (8, 0)
    torch.cuda.is_bf16_supported = lambda including_emulation=True: (
        torch.xpu.is_bf16_supported() if hasattr(torch.xpu, "is_bf16_supported") else True
    )
    torch.cuda.memory_allocated = lambda device=None: torch.xpu.memory_allocated(
        0 if device is None else _map_device(device)
    )
    torch.cuda.max_memory_allocated = lambda device=None: torch.xpu.max_memory_allocated(
        0 if device is None else _map_device(device)
    )
    torch.cuda.memory_reserved = lambda device=None: torch.xpu.memory_reserved(
        0 if device is None else _map_device(device)
    )
    torch.cuda.max_memory_reserved = lambda device=None: torch.xpu.max_memory_reserved(
        0 if device is None else _map_device(device)
    )
    torch.cuda.reset_peak_memory_stats = lambda device=None: torch.xpu.reset_peak_memory_stats(
        0 if device is None else _map_device(device)
    )
    torch.cuda.empty_cache = torch.xpu.empty_cache
    torch.cuda.synchronize = lambda device=None: torch.xpu.synchronize(
        0 if device is None else _map_device(device)
    )
    torch.cuda.manual_seed = torch.xpu.manual_seed
    torch.cuda.manual_seed_all = torch.xpu.manual_seed_all
    torch.cuda.mem_get_info = lambda device=None: torch.xpu.mem_get_info(
        0 if device is None else _map_device(device)
    )
    torch.cuda.Event = torch.xpu.Event
    torch.cuda.Stream = torch.xpu.Stream
    torch.cuda.current_stream = lambda device=None: torch.xpu.current_stream(
        0 if device is None else _map_device(device)
    )

    @contextmanager
    def _cuda_stream(stream_obj=None):
        with torch.xpu.stream(stream_obj):
            yield

    @contextmanager
    def _cuda_device_ctx(dev):
        with torch.xpu.device(_map_device(dev)):
            yield

    torch.cuda.stream = _cuda_stream
    torch.cuda.device = _cuda_device_ctx

    # 2. AMP autocast & GradScaler (both torch.cuda.amp and torch.amp("cuda"))
    def _autocast_xpu(device_type="cuda", dtype=None, enabled=True, cache_enabled=None):
        eff_type = "xpu" if (device_type is None or str(device_type).startswith("cuda")) else device_type
        eff_dtype = torch.bfloat16 if (eff_type == "xpu" and dtype is None) else dtype
        return _orig_amp_autocast(eff_type, dtype=eff_dtype, enabled=enabled, cache_enabled=cache_enabled)

    torch.amp.autocast = _autocast_xpu

    def _cuda_amp_autocast(enabled=True, dtype=torch.bfloat16, cache_enabled=True):
        return _orig_amp_autocast("xpu", dtype=dtype, enabled=enabled, cache_enabled=cache_enabled)

    def _grad_scaler_xpu(device="cuda", *args, **kwargs):
        eff_dev = "xpu" if (device is None or str(device).startswith("cuda")) else device
        return _orig_amp_grad_scaler(eff_dev, *args, **kwargs)

    torch.amp.GradScaler = _grad_scaler_xpu

    if not hasattr(torch.cuda, "amp"):
        import types
        torch.cuda.amp = types.SimpleNamespace()
    torch.cuda.amp.autocast = _cuda_amp_autocast
    torch.cuda.amp.GradScaler = lambda *args, **kwargs: _orig_amp_grad_scaler("xpu", *args, **kwargs)

    # 3. Tensor / Module / Factory / Generator redirection
    @wraps(_orig_tensor_to)
    def _tensor_to(self, *args, **kwargs):
        if args and _is_cuda_arg(args[0]):
            args = (_map_device(args[0]), *args[1:])
        if "device" in kwargs and _is_cuda_arg(kwargs["device"]):
            kwargs = dict(kwargs)
            kwargs["device"] = _map_device(kwargs["device"])
        return _orig_tensor_to(self, *args, **kwargs)

    @wraps(_orig_module_to)
    def _module_to(self, *args, **kwargs):
        if args and _is_cuda_arg(args[0]):
            args = (_map_device(args[0]), *args[1:])
        if "device" in kwargs and _is_cuda_arg(kwargs["device"]):
            kwargs = dict(kwargs)
            kwargs["device"] = _map_device(kwargs["device"])
        return _orig_module_to(self, *args, **kwargs)

    torch.Tensor.to = _tensor_to
    torch.nn.Module.to = _module_to
    torch.Tensor.cuda = lambda self, device=None, non_blocking=False, memory_format=torch.preserve_format: _orig_tensor_to(
        self, _map_device(0 if device is None else device), non_blocking=non_blocking, memory_format=memory_format
    )
    torch.nn.Module.cuda = lambda self, device=None: _orig_module_to(
        self, _map_device(0 if device is None else device)
    )

    for fname in ("empty", "zeros", "ones", "randn", "rand", "randint", "full", "arange", "linspace", "tensor", "as_tensor"):
        orig_fn = getattr(torch, fname, None)
        if orig_fn is None:
            continue

        def _make_factory(fn):
            @wraps(fn)
            def _wrapped(*args, **kwargs):
                dev = kwargs.get("device")
                if dev is not None and _is_cuda_arg(dev):
                    kwargs = dict(kwargs)
                    kwargs["device"] = _map_device(dev)
                return fn(*args, **kwargs)

            return _wrapped

        setattr(torch, fname, _make_factory(orig_fn))

    class _GeneratorShim(_orig_generator):
        def __new__(cls, device="cpu"):
            return _orig_generator(_map_device(device) if _is_cuda_arg(device) else device)

    torch.Generator = _GeneratorShim

    # 4. DataLoader pin_memory_device + distributed + backend flags
    from torch.utils.data import DataLoader

    _orig_dl_init = DataLoader.__init__

    @wraps(_orig_dl_init)
    def _dl_init(self, *args, **kwargs):
        if "pin_memory_device" in kwargs and isinstance(kwargs["pin_memory_device"], str):
            if kwargs["pin_memory_device"].strip().lower().startswith("cuda"):
                kwargs = dict(kwargs)
                kwargs["pin_memory_device"] = "xpu"
        return _orig_dl_init(self, *args, **kwargs)

    DataLoader.__init__ = _dl_init

    if hasattr(torch, "distributed") and hasattr(torch.distributed, "init_process_group"):
        _orig_init_pg = torch.distributed.init_process_group

        @wraps(_orig_init_pg)
        def _patched_init_pg(backend=None, *args, **kwargs):
            if sys.platform == "win32" and backend == "nccl":
                backend = "gloo"
            return _orig_init_pg(backend, *args, **kwargs)

        torch.distributed.init_process_group = _patched_init_pg

    if hasattr(torch.backends, "cuda") and not hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul = _SafeBackendAttrs(allow_tf32=True)
    elif hasattr(torch.backends, "cuda"):
        torch.backends.cuda.matmul.allow_tf32 = True

    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.enabled = False
    torch.backends.cudnn.is_available = lambda: False

    _INSTALLED = True
    if not quiet:
        print(f"[ARC-CUDA-TRAIN-SHIM] active: CUDA APIs -> {torch.xpu.get_device_name(0)} (xpu:0)", flush=True)
    return True
