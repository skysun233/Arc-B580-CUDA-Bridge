"""Auto-activate CUDA -> XPU training shim when ARC_CUDA_TRAIN_SHIM=1."""
import os

if os.environ.get("ARC_CUDA_TRAIN_SHIM") == "1":
    try:
        import train_cuda_xpu_shim
        train_cuda_xpu_shim.install()
    except Exception as exc:
        print(f"[ARC-CUDA-TRAIN-SHIM] warning: failed to auto-install ({exc})", flush=True)
