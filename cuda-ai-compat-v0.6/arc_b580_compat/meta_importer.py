"""Tail sys.meta_path fallback importer for CUDA-only Python libraries on Intel Arc B580."""
from __future__ import annotations

import importlib.abc
import importlib.machinery
import sys
import types

from . import bnb_shim, flash_attn_shim, ort_shim, pynvml_shim, xformers_shim

_TARGET_ROOTS = frozenset({"flash_attn", "xformers", "pynvml", "nvidia_smi", "bitsandbytes"})
_MODULE_TREES: dict[str, types.ModuleType] | None = None
_FINDER_INSTANCE = None
_ORT_HOOK_INSTALLED = False


def _ensure_trees() -> dict[str, types.ModuleType]:
    global _MODULE_TREES
    if _MODULE_TREES is None:
        trees: dict[str, types.ModuleType] = {}
        trees.update(flash_attn_shim.build_module_tree())
        trees.update(xformers_shim.build_module_tree())
        trees.update(pynvml_shim.build_module_tree())
        trees.update(bnb_shim.build_module_tree())
        for fullname, mod in trees.items():
            # Mark package-like roots with __path__ so `import pkg.sub` works cleanly.
            if fullname in _TARGET_ROOTS or fullname in ("xformers.ops", "xformers.ops.fmha", "bitsandbytes.nn"):
                mod.__path__ = []
        _MODULE_TREES = trees
    return _MODULE_TREES


class _ShimLoader(importlib.abc.Loader):
    def __init__(self, mod: types.ModuleType):
        self._mod = mod

    def create_module(self, spec):
        return self._mod

    def exec_module(self, module):
        return None


class _TailCompatFinder(importlib.abc.MetaPathFinder):
    """Appended to the tail of sys.meta_path so real installed packages always win."""

    def find_spec(self, fullname, path, target=None):
        del path, target
        root = fullname.split(".", 1)[0]
        if root not in _TARGET_ROOTS:
            return None
        trees = _ensure_trees()
        mod = trees.get(fullname)
        if mod is None:
            return None
        is_pkg = hasattr(mod, "__path__")
        spec = importlib.machinery.ModuleSpec(fullname, _ShimLoader(mod), is_package=is_pkg)
        if is_pkg:
            spec.submodule_search_locations = []
        return spec


class _OnnxRuntimePostImportHook(importlib.abc.MetaPathFinder):
    """Patches onnxruntime after any standard finder resolves it."""

    def __init__(self):
        self._in_hook = False

    def find_spec(self, fullname, path, target=None):
        if self._in_hook or fullname != "onnxruntime":
            return None
        # Wrap existing real spec loader if onnxruntime is installed.
        self._in_hook = True
        try:
            for finder in list(sys.meta_path):
                if finder is self or isinstance(finder, _TailCompatFinder):
                    continue
                spec = finder.find_spec(fullname, path, target)
                if spec is not None and spec.loader is not None:
                    orig_loader = spec.loader
                    orig_exec = getattr(orig_loader, "exec_module", None)
                    if orig_exec is not None and not getattr(orig_loader, "_arc_ort_wrapped", False):
                        def _wrapped_exec(mod, _orig=orig_exec):
                            _orig(mod)
                            ort_shim.patch_onnxruntime(mod)

                        orig_loader.exec_module = _wrapped_exec
                        orig_loader._arc_ort_wrapped = True
                    return spec
        finally:
            self._in_hook = False
        return None


def install_meta_finder() -> list[str]:
    global _FINDER_INSTANCE, _ORT_HOOK_INSTALLED
    if _FINDER_INSTANCE is None:
        _FINDER_INSTANCE = _TailCompatFinder()
        sys.meta_path.append(_FINDER_INSTANCE)

    if "onnxruntime" in sys.modules:
        ort_shim.patch_onnxruntime(sys.modules["onnxruntime"])
    elif not _ORT_HOOK_INSTALLED:
        sys.meta_path.insert(0, _OnnxRuntimePostImportHook())
        _ORT_HOOK_INSTALLED = True

    return sorted(_TARGET_ROOTS)
