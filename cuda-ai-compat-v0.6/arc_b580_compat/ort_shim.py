"""ONNX Runtime CUDAExecutionProvider -> DirectML / OpenVINO / CPU automatic rewrite."""
from __future__ import annotations

from functools import wraps

_PREFERRED_ORDER = (
    "DmlExecutionProvider",
    "OpenVINOExecutionProvider",
    "CPUExecutionProvider",
)


def rewrite_providers(providers, available: list[str] | tuple[str, ...]) -> list:
    """Replace CUDAExecutionProvider entries with best non-CUDA provider available on host."""
    avail_set = set(available or ("CPUExecutionProvider",))
    replacement = next((p for p in _PREFERRED_ORDER if p in avail_set), "CPUExecutionProvider")

    if providers is None:
        return [replacement]

    out = []
    seen = set()
    for item in providers:
        if isinstance(item, tuple) and len(item) >= 1:
            pname = item[0]
            eff_name = replacement if "CUDA" in str(pname) else pname
            entry = eff_name if eff_name != pname else item
        else:
            pname = str(item)
            eff_name = replacement if "CUDA" in pname else pname
            entry = eff_name

        key = entry[0] if isinstance(entry, tuple) else entry
        if key not in seen:
            seen.add(key)
            out.append(entry)
    return out


def patch_onnxruntime(ort_module) -> bool:
    """Wrap InferenceSession.__init__ so CUDAExecutionProvider never raises on Arc B580."""
    sess_cls = getattr(ort_module, "InferenceSession", None)
    if sess_cls is None or getattr(sess_cls.__init__, "_arc_b580_patched", False):
        return False

    orig_init = sess_cls.__init__
    orig_get_avail = getattr(ort_module, "get_available_providers", lambda: ["CPUExecutionProvider"])

    @wraps(orig_init)
    def _sess_init(self, path_or_bytes, sess_options=None, providers=None, provider_options=None, **kwargs):
        if providers is not None:
            providers = rewrite_providers(providers, orig_get_avail())
        return orig_init(self, path_or_bytes, sess_options=sess_options, providers=providers, provider_options=provider_options, **kwargs)

    _sess_init._arc_b580_patched = True
    sess_cls.__init__ = _sess_init
    return True
