"""Select TensorRT before any tensoracle native code enters the process."""

import ctypes
import os
import sys
from ctypes import wintypes
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path


@dataclass(frozen=True, slots=True)
class TensorRTRuntime:
    """The TensorRT library selected when importing tensoracle.

    Attributes:
        path: Absolute, resolved path of the loaded runtime library.
        version: TensorRT's major, minor, and patch version from that library.
    """

    path: Path
    version: tuple[int, int, int]


def _library_path(library: ctypes.CDLL) -> Path:
    if sys.platform == "win32":
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        filename = kernel.GetModuleFileNameW
        filename.argtypes = [wintypes.HMODULE, wintypes.LPWSTR, wintypes.DWORD]
        filename.restype = wintypes.DWORD
        size = 260
        while True:
            buffer = ctypes.create_unicode_buffer(size)
            length = filename(library._handle, buffer, size)
            if not length:
                raise ctypes.WinError(ctypes.get_last_error())
            if length < size:
                return Path(buffer.value).resolve()
            size *= 2

    class DlInfo(ctypes.Structure):
        _fields_ = [
            ("dli_fname", ctypes.c_char_p),
            ("dli_fbase", ctypes.c_void_p),
            ("dli_sname", ctypes.c_char_p),
            ("dli_saddr", ctypes.c_void_p),
        ]

    dladdr = ctypes.CDLL("libdl.so.2").dladdr
    dladdr.argtypes = [ctypes.c_void_p, ctypes.POINTER(DlInfo)]
    dladdr.restype = ctypes.c_int
    info = DlInfo()
    if not dladdr(ctypes.cast(library.getInferLibVersion, ctypes.c_void_p), ctypes.byref(info)):
        raise OSError("dladdr could not locate the loaded TensorRT library")
    return Path(os.fsdecode(info.dli_fname)).resolve()


def _pip_library(name: str) -> Path:
    # Importing tensorrt_libs would load every packaged library as a side effect.
    spec = find_spec("tensorrt_libs")
    if spec is None:
        raise ModuleNotFoundError("tensorrt_libs is not installed")
    for location in spec.submodule_search_locations or ():
        path = Path(location) / name
        if path.is_file():
            return path.resolve()
    raise FileNotFoundError(f"tensorrt_libs does not contain {name}")


def _installation_help() -> str:
    if sys.platform == "win32":
        host = (
            "Install NVIDIA's TensorRT runtime and put its DLL directory on PATH "
            "(or register it with os.add_dll_directory(...) before running import tensoracle)"
        )
    else:
        host = "Install the TensorRT runtime with apt (sudo apt-get install libnvinfer11)"
    return (
        f"{host}, including its builder resources, or run pip install 'tensoracle[tensorrt]'. "
        "Use TensorRT 11.2 or later, below 12."
    )


def _load_runtime():
    windows = sys.platform == "win32"
    name = "nvinfer_11.dll" if windows else "libnvinfer.so.11"
    libraries, directories = [], []
    try:
        if windows:
            try:
                # ctypes' default flags include os.add_dll_directory registrations.
                library = ctypes.CDLL(name)
            except OSError as default_error:
                try:
                    library = ctypes.CDLL(name, winmode=0)
                except OSError as path_error:
                    raise OSError(
                        f"default DLL search (including registered directories): {default_error}; "
                        f"standard DLL search (including PATH): {path_error}"
                    ) from path_error
        else:
            library = ctypes.CDLL(name, ctypes.RTLD_GLOBAL)
    except OSError as host_error:
        try:
            path = _pip_library(name)
            if windows:
                directories.append(os.add_dll_directory(str(path.parent)))
                library = ctypes.CDLL(str(path))
            else:
                library = ctypes.CDLL(str(path), ctypes.RTLD_GLOBAL)
        except (OSError, ImportError) as pip_error:
            raise ImportError(
                f"Cannot load TensorRT runtime {name}. "
                f"Host loader: {host_error}. pip tensorrt_libs: {pip_error}. "
                f"{_installation_help()}"
            ) from pip_error

    libraries.append(library)
    try:
        path = _library_path(library)
        version = library.getInferLibVersion
        version.argtypes = []
        version.restype = ctypes.c_int32
        encoded = version()
        runtime = TensorRTRuntime(path, (encoded // 10000, encoded // 100 % 100, encoded % 100))
        if windows:
            if not directories:
                directories.append(os.add_dll_directory(str(path.parent)))
            resources = sorted(path.parent.glob("nvinfer_builder_resource*_11.dll"))
            if not resources:
                raise FileNotFoundError(f"No TensorRT builder resource DLLs in {path.parent}")
            for resource in resources:
                libraries.append(ctypes.CDLL(str(resource)))
    except (OSError, AttributeError) as error:
        # Once nvinfer has loaded, never load the other source's copy into the
        # same process, even if a builder resource or version lookup fails.
        raise ImportError(
            f"Cannot initialize selected TensorRT runtime {library._name}: {error}. "
            f"{_installation_help()}"
        ) from error
    return runtime, libraries, directories


_runtime, _libraries, _dll_directories = _load_runtime()


def tensorrt_runtime() -> TensorRTRuntime:
    """Return the path and version of the runtime loaded during package import.

    Import first tries the host loader, then the optional ``tensorrt_libs``
    package if the host load fails. On Windows, the host search includes
    registered DLL directories first, then the standard search including PATH.
    The selected library and Windows DLL directory registrations remain alive
    for subsequent native imports.
    """
    return _runtime
