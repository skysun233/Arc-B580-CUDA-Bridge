"""Auto-activate Arc B580 full-ecosystem CUDA -> XPU compat when ARC_B580_COMPAT=1."""
import os

if os.environ.get("ARC_B580_COMPAT") == "1" or os.environ.get("ARC_CUDA_TRAIN_SHIM") == "1":
    import arc_b580_compat

    arc_b580_compat.install()
