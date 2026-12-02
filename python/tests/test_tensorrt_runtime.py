"""Import selects one TensorRT runtime before loading tensoracle's native code."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SOURCE = Path(__file__).resolve().parents[1] / "src"


def child(script, *arguments):
    environment = dict(os.environ)
    # Conan's build environment must not replace the host's normal runtime lookup.
    environment.pop("LD_LIBRARY_PATH", None)
    environment.pop("LD_PRELOAD", None)
    return subprocess.run(
        [sys.executable, "-I", "-c", script, str(SOURCE), *map(str, arguments)],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )


LINUX_IMPORT = r"""
import ctypes
import dataclasses
import importlib.abc
import json
import sys
from importlib.util import find_spec
from pathlib import Path

sys.path.insert(0, sys.argv[1])
route = sys.argv[2]
load = ctypes.CDLL
attempts = []
def controlled_load(name, *args, **kwargs):
    attempts.append(str(name))
    if name == 'libnvinfer.so.11' and route != 'host':
        raise OSError('host lookup: libnvinfer.so.11 is unavailable')
    if Path(str(name)).name == 'libnvinfer.so.11' and route == 'unloadable':
        raise OSError('pip lookup: a TensorRT dependency is unavailable')
    return load(name, *args, **kwargs)
ctypes.CDLL = controlled_load

class BlockPip(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, *args):
        if fullname == 'tensorrt_libs':
            raise ModuleNotFoundError('pip lookup: tensorrt_libs is not installed')
        if fullname in ('tensorrt', 'tensorrt_bindings'):
            raise AssertionError('runtime loading imported Python TensorRT bindings')
if route in ('host', 'missing'):
    sys.meta_path.insert(0, BlockPip())

try:
    import tensoracle
except ImportError:
    assert 'tensoracle._native' not in sys.modules
    raise
assert 'tensoracle._native' not in sys.modules
info = tensoracle.tensorrt_runtime()
assert isinstance(info, tensoracle.TensorRTRuntime)
assert info.path.is_absolute() and info.path.is_file()
assert isinstance(info.version, tuple) and len(info.version) == 3
assert all(isinstance(part, int) for part in info.version)
assert info.version[0] == 11 and info.version[1] >= 2
assert tensoracle.tensorrt_runtime() is info
try:
    info.path = Path('/replacement')
except dataclasses.FrozenInstanceError:
    pass
else:
    raise AssertionError('runtime details must be immutable')

def mapped_runtime():
    return sorted({str(Path(line.split(maxsplit=5)[5]).resolve())
        for line in Path('/proc/self/maps').read_text().splitlines()
        if len(line.split(maxsplit=5)) == 6
        and Path(line.split(maxsplit=5)[5]).name.startswith('libnvinfer.so.')})

assert mapped_runtime() == [str(info.path)]
# Load native code only after inspecting the runtime selected by package import.
# Reaching the version function also verifies the extension can use that runtime.
from tensoracle import _native
assert _native.tensorrt_version() == info.version
assert mapped_runtime() == [str(info.path)]
assert 'tensorrt' not in sys.modules and 'tensorrt_libs' not in sys.modules
print(json.dumps({'path': str(info.path), 'version': info.version,
                  'mapped': mapped_runtime(), 'attempts': attempts}))
"""


@pytest.mark.req("SP-TENSORACLE-084")
@pytest.mark.skipif(sys.platform != "linux", reason="Linux host and /proc/self/maps")
def test_import_prefers_host_runtime_and_keeps_one_library():
    """Import loads the host runtime before native code without looking up the pip package."""
    probe = child("import ctypes; ctypes.CDLL('libnvinfer.so.11')")
    if probe.returncode:
        pytest.skip("No host TensorRT runtime; the pip-only configuration is tested separately")
    result = child(LINUX_IMPORT, "host")
    assert result.returncode == 0, result.stdout + result.stderr
    info = json.loads(result.stdout)
    assert info["attempts"][0] == "libnvinfer.so.11"
    assert "tensorrt_libs" not in info["path"]
    assert info["mapped"] == [info["path"]]


@pytest.mark.req("SP-TENSORACLE-084")
@pytest.mark.skipif(sys.platform != "linux", reason="Linux host and /proc/self/maps")
def test_import_uses_real_pip_runtime_when_host_lookup_fails():
    """A failed host load selects the pip library and native imports retain that one runtime."""
    result = child(LINUX_IMPORT, "pip")
    assert result.returncode == 0, result.stdout + result.stderr
    info = json.loads(result.stdout)
    assert info["attempts"][0] == "libnvinfer.so.11"
    assert Path(info["path"]).parent.name == "tensorrt_libs"
    assert info["mapped"] == [info["path"]]


@pytest.mark.req("SP-TENSORACLE-084")
@pytest.mark.skipif(sys.platform != "linux", reason="Linux runtime names and installation")
@pytest.mark.parametrize("route", ["missing", "unloadable"])
def test_import_failure_explains_both_sources_and_installation(route):
    """Missing packages and unloadable pip libraries report both failures and installation routes."""
    result = child(LINUX_IMPORT, route)
    assert result.returncode != 0
    assert "ImportError:" in result.stderr
    assert "host lookup: libnvinfer.so.11 is unavailable" in result.stderr
    if route == "missing":
        assert "tensorrt_libs is not installed" in result.stderr
    else:
        assert "pip lookup: a TensorRT dependency is unavailable" in result.stderr
    assert "apt" in result.stderr and "libnvinfer11" in result.stderr
    assert "tensoracle[tensorrt]" in result.stderr


WINDOWS_IMPORT = r"""
import ctypes
import importlib.util
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, sys.argv[2])
root = Path(sys.argv[2])
route = sys.argv[3]
pip_routes = ('pip', 'pip-missing', 'pip-unloadable')
selected = root / ('tensorrt_libs' if route in pip_routes else 'host')
if route == 'builder-missing':
    for resource in selected.glob('nvinfer_builder_resource*.dll'):
        resource.unlink()
events = []
registrations = []
libraries = []

class Function:
    def __init__(self, call):
        self.call = call
    def __call__(self, *args):
        return self.call(*args)

def module_filename(handle, buffer, size):
    assert handle == 123
    value = str(selected / 'nvinfer_11.dll')
    if len(value) >= size:
        return size
    buffer.value = value
    return len(value)

def cdll(name, *args, **kwargs):
    name = str(name)
    events.append(['load', name, kwargs])
    if name == 'nvinfer_11.dll':
        assert not args
        assert kwargs in ({}, {'winmode': 0})
        assert not registrations
        if not kwargs and route in ('path', *pip_routes):
            raise OSError('registered directory lookup: host DLL is unavailable')
        if route in pip_routes:
            raise OSError('PATH lookup: host DLL dependency is unavailable')
    elif 'nvinfer_builder_resource' in name:
        assert str(selected) in registrations
        assert Path(name).parent == selected
        if route == 'builder-failure':
            raise OSError('builder resource dependency is unavailable')
    else:
        assert Path(name) == selected / 'nvinfer_11.dll'
        assert str(selected) in registrations
        assert not args and not kwargs
        if route == 'pip-unloadable':
            raise OSError('pip lookup: a TensorRT dependency is unavailable')
    library = SimpleNamespace(_handle=123, _name=name, getInferLibVersion=Function(lambda: 110201))
    libraries.append(library)
    return library

def win_dll(name, **kwargs):
    assert name == 'kernel32' and kwargs == {'use_last_error': True}
    return SimpleNamespace(GetModuleFileNameW=Function(module_filename))

class Registration:
    def __init__(self, path):
        self.path = path
    def __del__(self):
        events.append(['closed', self.path])

def add_directory(path):
    events.append(['directory', str(path)])
    registrations.append(str(path))
    return Registration(str(path))

ctypes.CDLL = cdll
ctypes.WinDLL = win_dll
os.add_dll_directory = add_directory
sys.platform = 'win32'
try:
    spec = importlib.util.spec_from_file_location('tensoracle', root / 'tensoracle/__init__.py')
    tensoracle = importlib.util.module_from_spec(spec)
    sys.modules['tensoracle'] = tensoracle
    spec.loader.exec_module(tensoracle)
except ImportError as error:
    if route not in ('builder-failure', 'builder-missing', 'pip-missing', 'pip-unloadable'):
        raise
    assert 'tensoracle._native' not in sys.modules
    print(json.dumps({'events': events, 'error': str(error)}))
else:
    assert route not in ('builder-failure', 'builder-missing', 'pip-missing', 'pip-unloadable')
    assert 'tensoracle._native' not in sys.modules
    info = tensoracle.tensorrt_runtime()
    assert info.path == selected / 'nvinfer_11.dll'
    assert info.version == (11, 2, 1)
    import gc
    gc.collect()
    assert not any(event[0] == 'closed' for event in events)
    assert registrations[-1] == str(root / 'tensoracle/cpp/bin')
    print(json.dumps({'events': events}))
"""


@pytest.fixture
def windows_package(tmp_path):
    shutil.copytree(SOURCE / "tensoracle", tmp_path / "tensoracle")
    (tmp_path / "tensoracle/cpp/bin").mkdir(parents=True)
    for name in ("host", "tensorrt_libs"):
        directory = tmp_path / name
        directory.mkdir()
        (directory / "nvinfer_11.dll").touch()
        (directory / "nvinfer_builder_resource_sm120_11.dll").touch()
        (directory / "nvinfer_builder_resource_sm80_11.dll").touch()
    # Discovery must inspect the package location without running its initializer.
    (tmp_path / "tensorrt_libs/__init__.py").write_text(
        "raise AssertionError('executed tensorrt_libs')\n", encoding="utf-8"
    )
    return tmp_path


@pytest.mark.req("SP-TENSORACLE-084")
@pytest.mark.req("SP-TENSORACLE-069")
@pytest.mark.parametrize(
    "route", ["registered", "path", "pip", "builder-failure", "builder-missing"]
)
def test_windows_registers_selected_directory_and_loads_its_builder_resources(
    windows_package, route
):
    """Windows tries registered directories, then PATH, then pip, retaining one runtime's resources."""
    result = child(WINDOWS_IMPORT, windows_package, route)
    assert result.returncode == 0, result.stdout + result.stderr
    info = json.loads(result.stdout)
    events = info["events"]
    selected = windows_package / ("tensorrt_libs" if route == "pip" else "host")
    attempts = [["load", "nvinfer_11.dll", {}]]
    if route in ("path", "pip"):
        attempts.append(["load", "nvinfer_11.dll", {"winmode": 0}])
    assert events[: len(attempts)] == attempts
    runtime_loads = [event for event in events if Path(event[1]).name == "nvinfer_11.dll"]
    if route == "pip":
        attempts.append(["load", str(selected / "nvinfer_11.dll"), {}])
    assert runtime_loads == attempts
    register = events.index(["directory", str(selected)])
    resources = [event for event in events if "nvinfer_builder_resource" in event[1]]
    if route == "builder-missing":
        assert not resources
        assert "builder resource" in info["error"]
        return
    assert resources
    assert all(events.index(event) > register for event in resources)
    assert all(Path(event[1]).parent == selected for event in resources)
    if route == "builder-failure":
        assert "builder resource dependency is unavailable" in info["error"]
    else:
        assert [Path(event[1]).name for event in resources] == [
            "nvinfer_builder_resource_sm120_11.dll",
            "nvinfer_builder_resource_sm80_11.dll",
        ]


@pytest.mark.req("SP-TENSORACLE-084")
@pytest.mark.parametrize("route", ["pip-missing", "pip-unloadable"])
def test_windows_failure_explains_each_search_and_installation(windows_package, route):
    """Windows import failures explain both host searches, pip failure and DLL directory setup."""
    if route == "pip-missing":
        (windows_package / "tensorrt_libs/nvinfer_11.dll").unlink()
    result = child(WINDOWS_IMPORT, windows_package, route)
    assert result.returncode == 0, result.stdout + result.stderr
    info = json.loads(result.stdout)
    assert info["events"][:2] == [
        ["load", "nvinfer_11.dll", {}],
        ["load", "nvinfer_11.dll", {"winmode": 0}],
    ]
    error = info["error"]
    assert "registered directory lookup: host DLL is unavailable" in error
    assert "PATH lookup: host DLL dependency is unavailable" in error
    if route == "pip-missing":
        assert "tensorrt_libs does not contain nvinfer_11.dll" in error
    else:
        assert "pip lookup: a TensorRT dependency is unavailable" in error
    assert "PATH" in error and "os.add_dll_directory" in error
    assert "before" in error and "import tensoracle" in error
    assert "builder resources" in error and "tensoracle[tensorrt]" in error
