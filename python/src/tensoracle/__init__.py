"""Load TensorRT, compare outputs, produce cubins, manage caches, and convert checkpoints."""

import os as _os
import sys as _sys
from importlib import import_module as _import_module
from pathlib import Path as _Path

from ._runtime import TensorRTRuntime, tensorrt_runtime

if _sys.platform == "win32":
    # Keep the registration alive for bindings imported later in this process.
    # Editable installs keep Python sources and native files in different package paths.
    _dll_root = next(
        _Path(location) / "cpp" / "bin"
        for location in __path__
        if (_Path(location) / "cpp" / "bin").is_dir()
    )
    _dll_directory = _os.add_dll_directory(str(_dll_root))

__all__ = [
    "OutputComparison",
    "TensorRTRuntime",
    "compare_outputs",
    "tensorrt_runtime",
]


def __getattr__(name: str):
    if name not in ("OutputComparison", "compare_outputs"):
        raise AttributeError(name)
    value = getattr(_import_module("._comparison", __name__), name)
    globals()[name] = value
    return value
