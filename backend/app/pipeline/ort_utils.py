"""
Shared ONNX Runtime session builder with safe CUDA DLL lookup and CPU fallback.
"""
from __future__ import annotations

import os
import sys

import onnxruntime as ort

_CUDA_DIR_ADDED = False


def create_ort_session(model_path: str, intra_op_threads: int = 4) -> ort.InferenceSession:
    """Create an ONNX Runtime session preferring CUDA when available, else CPU."""
    global _CUDA_DIR_ADDED
    if not _CUDA_DIR_ADDED and sys.platform == "win32":
        cuda_dir = os.environ.get("RELI_CUDA_DLL_DIR", "").strip()
        if cuda_dir and os.path.isdir(cuda_dir):
            try:
                os.add_dll_directory(cuda_dir)
                os.environ["PATH"] = cuda_dir + os.pathsep + os.environ.get("PATH", "")
            except Exception:
                pass
        _CUDA_DIR_ADDED = True

    if hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls()
        except Exception:
            pass

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = max(1, int(intra_op_threads))
    avail = set(ort.get_available_providers())
    providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in avail]
    if not providers:
        providers = ["CPUExecutionProvider"]
    return ort.InferenceSession(str(model_path), opts, providers=providers)
