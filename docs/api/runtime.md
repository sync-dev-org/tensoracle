# TensorRT runtime

Automatic runtime selection and this API are available from tensoracle 2.9.0.

`import tensoracle` loads one TensorRT runtime before loading tensoracle's native
extension or shared library. Import tensoracle before your model's native binding:

```python
import tensoracle

runtime = tensoracle.tensorrt_runtime()
print(runtime.path)
print(runtime.version)  # (major, minor, patch)

import my_model
```

`TensorRTRuntime` is an immutable dataclass. Its `path` is the absolute, resolved
`pathlib.Path` of the library actually loaded; `version` is a tuple of three
integers reported by that library. Calling `tensorrt_runtime()` returns the same
details without loading another runtime.

## Runtime selection

1. Tensoracle asks the host loader for `libnvinfer.so.11` on Linux and WSL2, or
   `nvinfer_11.dll` on Windows. A standard Linux apt installation needs no extra
   library path. From tensoracle 2.9.1, Windows first uses Python's default DLL
   search, which includes directories registered with `os.add_dll_directory`.
   If that load fails, it tries the standard Windows search, including `PATH`.
2. If the host load fails, tensoracle locates the optional `tensorrt_libs` package
   and loads its runtime by absolute path. Install it with
   `pip install 'tensoracle[tensorrt]'`.
3. On Windows, tensoracle keeps the selected runtime's directory registered for
   DLL lookup and loads the builder resource DLLs from that same directory. It
   also retains its own `tensoracle/cpp/bin` registration for model bindings.

On Windows with tensoracle 2.9.1 or later, register the host runtime's directory
before importing tensoracle and keep the returned object alive:

```python
import os

tensorrt_directory = os.add_dll_directory(r"C:\path\to\TensorRT\bin")
import tensoracle

print(tensoracle.tensorrt_runtime())
import my_model
```

Alternatively, put that directory on the process's `PATH` before launching
Python. Tensoracle 2.9.0 uses only the standard Windows search for the host
runtime; upgrade to 2.9.1 or later to use `os.add_dll_directory` for that search.

The host runtime takes precedence even when the extra is installed. Tensoracle
keeps the selected library loaded for the process lifetime and does not import
the TensorRT Python bindings. Once a runtime has loaded, a failure to inspect it
or load its Windows builder resources stops import without loading the other
runtime.

If the `tensoracle[tensorrt]` extra is installed and tensoracle selects the host
runtime, importing TensorRT's Python bindings with `import tensorrt` in the same
process also loads the pip runtime. The process then contains two TensorRT
runtimes. Applications that also use TensorRT's Python bindings must provide
only one runtime installation: omit the extra when using the host runtime, or
make the host runtime unavailable to the loader when using the pip runtime.

All tensoracle Python entry points, including checkpoint conversion and cache
commands, pass through this package initialization. They therefore require a
loadable TensorRT runtime, even when the operation itself uses no GPU.

## Import errors

When neither runtime can load, `import tensoracle` raises `ImportError`. The
message contains both the host loader's failure and the pip runtime's failure,
followed by installation instructions. On Windows from 2.9.1, it includes the
failure from each host search: the default search including registered DLL
directories, then the standard search including `PATH`. For example, on Linux:

```text
ImportError: Cannot load TensorRT runtime libnvinfer.so.11. Host loader: ...
pip tensorrt_libs: tensorrt_libs is not installed. Install the TensorRT runtime
with apt (sudo apt-get install libnvinfer11), including its builder resources,
or run pip install 'tensoracle[tensorrt]'. Use TensorRT 11.2 or later, below 12.
```

Configure NVIDIA's package repository before installing the Linux apt package.
On Windows, install the full TensorRT runtime with its builder resources and
dependencies. See [runtime installation](../tensorrt-sdk.md#install-the-runtime).

## API

::: tensoracle.TensorRTRuntime

::: tensoracle.tensorrt_runtime
