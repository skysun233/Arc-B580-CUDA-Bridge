"""Arc B580 full-ecosystem CUDA -> Intel XPU Python compatibility package (v0.6)."""
from __future__ import annotations

import os
from . import meta_importer, torch_cuda_shim

__version__ = "0.6.0"


def install(quiet: bool | None = None, enable_third_party: bool | None = None) -> dict:
    """Install PyTorch CUDA->XPU redirection and tail third-party CUDA shims."""
    if enable_third_party is None:
        enable_third_party = os.environ.get("ARC_B580_NO_THIRD_PARTY_SHIMS", "0") != "1"

    torch_ok = torch_cuda_shim.install(quiet=quiet)
    shims = meta_importer.install_meta_finder() if (torch_ok and enable_third_party) else []
    return {
        "version": __version__,
        "torch_cuda_active": torch_ok,
        "third_party_shims": shims,
    }


__all__ = ["__version__", "install"]
