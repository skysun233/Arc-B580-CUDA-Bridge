"""Drop-in pynvml / nvidia_smi shim backed by torch.xpu telemetry."""
from __future__ import annotations

import types
from dataclasses import dataclass


class NVMLError(Exception):
    pass


@dataclass
class _MemInfo:
    total: int
    free: int
    used: int


@dataclass
class _UtilInfo:
    gpu: int
    memory: int


def _idx_from_handle(handle) -> int:
    return int(handle) if isinstance(handle, int) else 0


def nvmlInit():
    return None


def nvmlInitWithFlags(flags: int = 0):
    return None


def nvmlShutdown():
    return None


def nvmlSystemGetDriverVersion() -> str:
    return "550.90.arcb580"


def nvmlSystemGetNVMLVersion() -> str:
    return "12.550.arcb580"


def nvmlDeviceGetCount() -> int:
    import torch

    return max(1, torch.xpu.device_count()) if torch.xpu.is_available() else 0


def nvmlDeviceGetHandleByIndex(index: int = 0) -> int:
    cnt = nvmlDeviceGetCount()
    if index < 0 or index >= cnt:
        raise NVMLError(f"Invalid GPU index: {index}")
    return int(index)


def nvmlDeviceGetName(handle) -> str:
    import torch

    return torch.xpu.get_device_name(_idx_from_handle(handle))


def nvmlDeviceGetMemoryInfo(handle, version=None) -> _MemInfo:
    import torch

    idx = _idx_from_handle(handle)
    free_b, total_b = torch.xpu.mem_get_info(idx)
    used_b = max(0, int(total_b) - int(free_b))
    return _MemInfo(total=int(total_b), free=int(free_b), used=used_b)


def nvmlDeviceGetComputeCapability(handle) -> tuple[int, int]:
    return (8, 6)


def nvmlDeviceGetUtilizationRates(handle) -> _UtilInfo:
    info = nvmlDeviceGetMemoryInfo(handle)
    mem_pct = int((info.used * 100) / info.total) if info.total > 0 else 0
    return _UtilInfo(gpu=0, memory=mem_pct)


def nvmlDeviceGetTemperature(handle, sensor_type: int = 0) -> int:
    return 45


def nvmlDeviceGetPowerUsage(handle) -> int:
    return 35000


def nvmlDeviceGetUUID(handle) -> str:
    return f"GPU-ARC-B580-{_idx_from_handle(handle):04d}"


def build_module_tree() -> dict[str, types.ModuleType]:
    pynvml = types.ModuleType("pynvml")
    nsmi = types.ModuleType("nvidia_smi")
    exports = {
        "__version__": "12.550.arcb580",
        "NVMLError": NVMLError,
        "NVML_TEMPERATURE_GPU": 0,
        "nvmlInit": nvmlInit,
        "nvmlInitWithFlags": nvmlInitWithFlags,
        "nvmlShutdown": nvmlShutdown,
        "nvmlSystemGetDriverVersion": nvmlSystemGetDriverVersion,
        "nvmlSystemGetNVMLVersion": nvmlSystemGetNVMLVersion,
        "nvmlDeviceGetCount": nvmlDeviceGetCount,
        "nvmlDeviceGetHandleByIndex": nvmlDeviceGetHandleByIndex,
        "nvmlDeviceGetName": nvmlDeviceGetName,
        "nvmlDeviceGetMemoryInfo": nvmlDeviceGetMemoryInfo,
        "nvmlDeviceGetComputeCapability": nvmlDeviceGetComputeCapability,
        "nvmlDeviceGetUtilizationRates": nvmlDeviceGetUtilizationRates,
        "nvmlDeviceGetTemperature": nvmlDeviceGetTemperature,
        "nvmlDeviceGetPowerUsage": nvmlDeviceGetPowerUsage,
        "nvmlDeviceGetUUID": nvmlDeviceGetUUID,
    }
    for mod in (pynvml, nsmi):
        for k, v in exports.items():
            setattr(mod, k, v)
    return {"pynvml": pynvml, "nvidia_smi": nsmi}
