"""Deep zero-code-change CUDA -> Intel XPU shim for PyTorch on Intel Arc B580."""
from __future__ import annotations

import os
import sys
import types
from contextlib import contextmanager
from functools import wraps

_INSTALLED = False


def _clamp_xpu_idx(idx: int) -> int:
    import torch

    cnt = max(1, torch.xpu.device_count())
    return min(max(int(idx), 0), cnt - 1)


def _map_device(dev):
    import torch

    if dev is None:
        return None
    if isinstance(dev, int):
        return torch.device(f"xpu:{_clamp_xpu_idx(dev)}")
    if isinstance(dev, str):
        s = dev.strip().lower()
        if s == "cuda":
            return torch.device("xpu:0")
        if s.startswith("cuda:"):
            suffix = s.split(":", 1)[1]
            idx = int(suffix) if suffix.isdigit() else 0
            return torch.device(f"xpu:{_clamp_xpu_idx(idx)}")
        return dev
    if isinstance(dev, torch.device) and dev.type == "cuda":
        idx = 0 if dev.index is None else int(dev.index)
        return torch.device(f"xpu:{_clamp_xpu_idx(idx)}")
    return dev


def _map_device_ordinal(device=None) -> int:
    if device is None:
        return 0
    if isinstance(device, int):
        return _clamp_xpu_idx(device)
    mapped = _map_device(device)
    if hasattr(mapped, "index") and mapped.index is not None:
        return _clamp_xpu_idx(int(mapped.index))
    return 0


def _is_cuda_arg(dev) -> bool:
    import torch

    if isinstance(dev, int):
        return True
    if isinstance(dev, str):
        s = dev.strip().lower()
        return s == "cuda" or s.startswith("cuda:")
    if isinstance(dev, torch.device):
        return dev.type == "cuda"
    return False


class _CudaDevicePropertiesProxy:
    """Presents CUDA-expected attributes (.major, .minor, .multi_processor_count) over XPU props."""

    def __init__(self, xpu_props):
        self._p = xpu_props
        self.major = 8
        self.minor = 6
        self.multi_processor_count = int(getattr(xpu_props, "gpu_subslice_count", 20) or 20)
        self.warp_size = 32
        self.is_integrated = int(getattr(xpu_props, "is_integrated_gpu", 0) or 0)

    def __getattr__(self, name: str):
        return getattr(self._p, name)

    def __repr__(self) -> str:
        return (
            f"_CudaDevicePropertiesProxy(name={getattr(self._p, 'name', 'Intel Arc B580')!r}, "
            f"major={self.major}, minor={self.minor}, "
            f"total_memory={getattr(self._p, 'total_memory', 0)}, "
            f"multi_processor_count={self.multi_processor_count})"
        )


class _SafeBackendAttrs:
    def __init__(self, **defaults):
        for k, v in defaults.items():
            setattr(self, k, v)

    def __getattr__(self, _name):
        return False


class _CUDAGraphShim:
    """Safe no-op CUDA Graph compatibility wrapper on XPU."""

    def capture_begin(self, pool=None, capture_error_mode: str = "global"):
        return None

    def capture_end(self):
        return None

    def replay(self):
        return None

    def reset(self):
        return None

    def pool(self):
        return (0, 0)

    def enable_debug_mode(self):
        return None


def _patch_safetensors():
    try:
        import safetensors.torch as st_torch
    except Exception:
        return False

    if getattr(st_torch.load_file, "_arc_b580_patched", False):
        return True

    _orig_load_file = st_torch.load_file

    @wraps(_orig_load_file)
    def _load_file_shim(filename, device="cpu"):
        import torch

        if isinstance(device, str) and device.strip().lower().startswith("cuda"):
            target = _map_device(device)
        elif isinstance(device, int):
            target = torch.device(f"xpu:{_clamp_xpu_idx(device)}")
        else:
            return _orig_load_file(filename, device=device)

        try:
            return _orig_load_file(filename, device=str(target))
        except Exception:
            tensors = _orig_load_file(filename, device="cpu")
            return {k: v.to(target) for k, v in tensors.items()}

    _load_file_shim._arc_b580_patched = True
    st_torch.load_file = _load_file_shim
    return True


def install(quiet: bool | None = None) -> bool:
    """Install all torch.cuda, torch.amp, Tensor/Module, and safetensors XPU redirections."""
    global _INSTALLED
    if _INSTALLED:
        return True

    import torch

    if torch.cuda.is_available() or not torch.xpu.is_available():
        return False

    if quiet is None:
        quiet = os.environ.get("ARC_B580_COMPAT_QUIET", os.environ.get("ARC_CUDA_TRAIN_SHIM_QUIET", "0")) == "1"

    _orig_tensor_to = torch.Tensor.to
    _orig_module_to = torch.nn.Module.to
    _orig_generator = torch.Generator
    _orig_amp_autocast = torch.amp.autocast
    _orig_amp_grad_scaler = torch.amp.GradScaler
    _orig_torch_load = torch.load

    # 1. Core torch.cuda API -> torch.xpu
    torch.cuda.is_available = lambda: True
    torch.cuda.is_initialized = lambda: True
    torch.cuda.init = lambda: None
    torch.cuda.device_count = torch.xpu.device_count
    torch.cuda.current_device = torch.xpu.current_device
    torch.cuda.set_device = lambda dev: torch.xpu.set_device(_map_device_ordinal(dev))
    torch.cuda.get_device_name = lambda device=None: torch.xpu.get_device_name(_map_device_ordinal(device))
    torch.cuda.get_device_properties = lambda device=0: _CudaDevicePropertiesProxy(
        torch.xpu.get_device_properties(_map_device_ordinal(device))
    )
    torch.cuda.get_device_capability = lambda device=None: (8, 6)
    torch.cuda.is_bf16_supported = lambda including_emulation=True: (
        torch.xpu.is_bf16_supported() if hasattr(torch.xpu, "is_bf16_supported") else True
    )
    torch.cuda.memory_allocated = lambda device=None: torch.xpu.memory_allocated(_map_device_ordinal(device))
    torch.cuda.max_memory_allocated = lambda device=None: torch.xpu.max_memory_allocated(_map_device_ordinal(device))
    torch.cuda.memory_reserved = lambda device=None: torch.xpu.memory_reserved(_map_device_ordinal(device))
    torch.cuda.max_memory_reserved = lambda device=None: torch.xpu.max_memory_reserved(_map_device_ordinal(device))
    torch.cuda.reset_peak_memory_stats = lambda device=None: torch.xpu.reset_peak_memory_stats(_map_device_ordinal(device))
    torch.cuda.reset_accumulated_memory_stats = lambda device=None: (
        torch.xpu.reset_accumulated_memory_stats(_map_device_ordinal(device))
        if hasattr(torch.xpu, "reset_accumulated_memory_stats")
        else None
    )
    torch.cuda.memory_stats = lambda device=None: (
        torch.xpu.memory_stats(_map_device_ordinal(device)) if hasattr(torch.xpu, "memory_stats") else {}
    )
    torch.cuda.empty_cache = torch.xpu.empty_cache
    torch.cuda.ipc_collect = lambda: None
    torch.cuda.synchronize = lambda device=None: torch.xpu.synchronize(_map_device_ordinal(device))
    torch.cuda.manual_seed = torch.xpu.manual_seed
    torch.cuda.manual_seed_all = torch.xpu.manual_seed_all
    torch.cuda.mem_get_info = lambda device=None: torch.xpu.mem_get_info(_map_device_ordinal(device))
    torch.cuda.Event = torch.xpu.Event
    torch.cuda.Stream = torch.xpu.Stream
    torch.cuda.current_stream = lambda device=None: torch.xpu.current_stream(_map_device_ordinal(device))
    torch.cuda.CUDAGraph = _CUDAGraphShim

    if hasattr(torch.xpu, "get_rng_state"):
        torch.cuda.get_rng_state = lambda device="cuda": torch.xpu.get_rng_state(_map_device_ordinal(device))
    if hasattr(torch.xpu, "set_rng_state"):
        torch.cuda.set_rng_state = lambda new_state, device="cuda": torch.xpu.set_rng_state(
            new_state, _map_device_ordinal(device)
        )

    @contextmanager
    def _cuda_stream(stream_obj=None):
        with torch.xpu.stream(stream_obj):
            yield

    @contextmanager
    def _cuda_device_ctx(dev):
        with torch.xpu.device(_map_device_ordinal(dev)):
            yield

    @contextmanager
    def _cuda_graph_ctx(cuda_graph, pool=None, stream=None, capture_error_mode="global"):
        cuda_graph.capture_begin(pool=pool, capture_error_mode=capture_error_mode)
        try:
            yield
        finally:
            cuda_graph.capture_end()

    torch.cuda.stream = _cuda_stream
    torch.cuda.device = _cuda_device_ctx
    torch.cuda.graph = _cuda_graph_ctx
    torch.cuda.is_current_stream_capturing = lambda: False

    # 2. AMP autocast & GradScaler (both torch.cuda.amp and torch.amp)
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
        torch.cuda.amp = types.SimpleNamespace()
    torch.cuda.amp.autocast = _cuda_amp_autocast
    torch.cuda.amp.GradScaler = lambda *args, **kwargs: _orig_amp_grad_scaler("xpu", *args, **kwargs)

    # 3. Tensor / Module / Factory / Generator / torch.load / safetensors redirection
    @wraps(_orig_tensor_to)
    def _tensor_to(self, *args, **kwargs):
        if args and isinstance(args[0], (str, torch.device)) and _is_cuda_arg(args[0]):
            args = (_map_device(args[0]), *args[1:])
        if "device" in kwargs and kwargs["device"] is not None and _is_cuda_arg(kwargs["device"]):
            kwargs = dict(kwargs)
            kwargs["device"] = _map_device(kwargs["device"])
        return _orig_tensor_to(self, *args, **kwargs)

    @wraps(_orig_module_to)
    def _module_to(self, *args, **kwargs):
        if args and isinstance(args[0], (str, torch.device)) and _is_cuda_arg(args[0]):
            args = (_map_device(args[0]), *args[1:])
        if "device" in kwargs and kwargs["device"] is not None and _is_cuda_arg(kwargs["device"]):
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
            eff_dev = _map_device(device) if isinstance(device, (str, torch.device)) and _is_cuda_arg(device) else device
            return _orig_generator(eff_dev)

    torch.Generator = _GeneratorShim

    @wraps(_orig_torch_load)
    def _torch_load_shim(f, map_location=None, *args, **kwargs):
        if map_location is not None:
            if isinstance(map_location, (str, torch.device)) and _is_cuda_arg(map_location):
                map_location = _map_device(map_location)
            elif isinstance(map_location, dict):
                map_location = {
                    k: (_map_device(v) if isinstance(v, (str, torch.device)) and _is_cuda_arg(v) else v)
                    for k, v in map_location.items()
                }
            elif callable(map_location):
                orig_fn = map_location

                def _wrapped_map_loc(storage, location):
                    loc = _map_device(location) if isinstance(location, str) and _is_cuda_arg(location) else location
                    res = orig_fn(storage, loc)
                    return _map_device(res) if isinstance(res, (str, torch.device)) and _is_cuda_arg(res) else res

                map_location = _wrapped_map_loc
        return _orig_torch_load(f, map_location=map_location, *args, **kwargs)

    torch.load = _torch_load_shim
    _patch_safetensors()

    # 4. DataLoader pin_memory_device + distributed + backend SDPA/matmul flags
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

    if hasattr(torch.backends, "cuda"):
        if not hasattr(torch.backends.cuda, "matmul"):
            torch.backends.cuda.matmul = _SafeBackendAttrs(allow_tf32=True)
        else:
            torch.backends.cuda.matmul.allow_tf32 = True
        for name, default in (
            ("enable_flash_sdp", lambda enabled=True: None),
            ("enable_mem_efficient_sdp", lambda enabled=True: None),
            ("enable_math_sdp", lambda enabled=True: None),
            ("flash_sdp_enabled", lambda: True),
            ("mem_efficient_sdp_enabled", lambda: True),
            ("math_sdp_enabled", lambda: True),
        ):
            if not hasattr(torch.backends.cuda, name):
                setattr(torch.backends.cuda, name, default)
        if not hasattr(torch.backends.cuda, "sdp_kernel"):
            @contextmanager
            def _sdp_kernel(**_kwargs):
                yield
            torch.backends.cuda.sdp_kernel = _sdp_kernel

    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.enabled = False
    torch.backends.cudnn.is_available = lambda: False

    _INSTALLED = True
    if not quiet:
        print(f"[ARC-B580-COMPAT] torch.cuda -> {torch.xpu.get_device_name(0)} (xpu:0, sm_86 compat)", flush=True)
    return True
