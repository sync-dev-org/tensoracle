"""Check Windows release assets and the combined Linux/Windows release record."""

import hashlib
import importlib.util
import io
import json
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def release_tools():
    path = ROOT / "tools/build_distributions.py"
    if not path.is_file():
        pytest.skip("development release tools are absent from the public snapshot")
    spec = importlib.util.spec_from_file_location("build_distributions", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def windows_tools():
    path = ROOT / "tools/windows_distributions.py"
    if not (ROOT / "tools/build_distributions.py").is_file():
        pytest.skip("development release tools are absent from the public snapshot")
    spec = importlib.util.spec_from_file_location("windows_distributions", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def runtime_probe():
    path = ROOT / "tools/windows_runtime_probe.py"
    if not path.is_file():
        pytest.skip("development release tools are absent from the public snapshot")
    spec = importlib.util.spec_from_file_location("windows_runtime_probe", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def loaded_dlls(runtime_probe, tmp_path, monkeypatch):
    directory = tmp_path / "host-runtime"
    directory.mkdir()
    paths = [
        directory / "nvinfer_11.dll",
        directory / "nvinfer_builder_resource_sm80_11.dll",
        directory / "nvinfer_builder_resource_sm120_11.dll",
    ]
    for path in paths:
        path.touch()
    handles = {path.name: index for index, path in enumerate(paths, 1)}
    actual = dict(enumerate(paths, 1))
    calls = []

    def module_handle(name):
        calls.append(name)
        return handles.get(name)

    def module_filename(handle, buffer, size):
        value = str(actual[handle])
        assert len(value) < size
        buffer.value = value
        return len(value)

    def kernel(name, **kwargs):
        assert name == "kernel32" and kwargs == {"use_last_error": True}
        return SimpleNamespace(GetModuleHandleW=module_handle, GetModuleFileNameW=module_filename)

    monkeypatch.setattr(runtime_probe.ctypes, "WinDLL", kernel, raising=False)
    return paths, handles, actual, calls


def test_runtime_probe_checks_the_runtime_and_all_builder_resources(runtime_probe, loaded_dlls):
    """The probe records actual DLL paths and verifies every selected builder resource."""
    paths, _handles, _actual, calls = loaded_dlls
    loaded = runtime_probe.loaded_libraries(paths)
    assert loaded == {path.name: str(path) for path in paths}
    assert calls == [path.name for path in paths]


@pytest.mark.parametrize("resource", [False, True], ids=["runtime", "builder"])
@pytest.mark.parametrize("defect", ["missing", "foreign-directory"])
def test_runtime_probe_rejects_missing_or_foreign_dlls(
    runtime_probe, loaded_dlls, tmp_path, resource, defect
):
    """A missing DLL or one loaded from another installation fails runtime verification."""
    paths, handles, actual, _calls = loaded_dlls
    selected = paths[1 if resource else 0]
    if defect == "missing":
        del handles[selected.name]
    else:
        actual[handles[selected.name]] = tmp_path / "other-installation" / selected.name
    with pytest.raises(AssertionError, match=selected.name):
        runtime_probe.loaded_libraries(paths)


def test_windows_sdk_reuses_every_wheel_sdk_byte(release_tools, tmp_path):
    """The ZIP copies headers, DLL, import library, and CMake files without another compile."""
    wheel = tmp_path / "tensoracle-2.5.2-cp312-abi3-win_amd64.whl"
    files = {
        "tensoracle/cpp/include/tensoracle/tensoracle.h": b"public C ABI\n",
        "tensoracle/cpp/bin/tensoracle-2.dll": b"MZ-wheel-library",
        "tensoracle/cpp/lib/tensoracle.lib": b"import-library",
        "tensoracle/cpp/lib/cmake/tensoracle/tensoracleConfig.cmake": b"relative CMake\n",
        "tensoracle/cpp/licenses/miniz/LICENSE": b"miniz\n",
        "tensoracle-2.5.2.dist-info/licenses/LICENSE": b"MIT\n",
        "tensoracle/_native.pyd": b"MZ-binding",
    }
    with zipfile.ZipFile(wheel, "w") as archive:
        for name, value in files.items():
            archive.writestr(name, value)

    sdk = release_tools.create_cpp_sdk(wheel, tmp_path / "work", "2.5.2")

    assert sdk.name == "tensoracle-sdk-2.5.2-windows-x86_64.zip"
    with zipfile.ZipFile(sdk) as archive:
        assert set(archive.namelist()) == {
            *(name for name in files if name.startswith("tensoracle/cpp/")),
            "tensoracle/cpp/licenses/tensoracle/LICENSE",
        }
        for name, value in files.items():
            if name.startswith("tensoracle/cpp/"):
                assert archive.read(name) == value
        assert archive.read("tensoracle/cpp/licenses/tensoracle/LICENSE") == b"MIT\n"
    releases = json.loads((tmp_path / "sdk-release.json").read_text())
    assert set(releases) == {"windows"}
    assert releases["windows"]["sha256"] == hashlib.sha256(sdk.read_bytes()).hexdigest()


@pytest.mark.parametrize(
    "path", [r"C:\Users\builder\work", "C:/Users/builder/.conan2", r"D:\build\_work"]
)
def test_public_windows_files_reject_build_machine_paths(release_tools, tmp_path, path):
    """PE and CMake files cannot retain a developer's directory or Conan storage path."""
    artifact = tmp_path / "tensoracle.dll"
    artifact.write_bytes(b"MZ\0" + path.encode() + b"\0")
    with pytest.raises(AssertionError, match="build path"):
        release_tools.check_build_paths(artifact)


@pytest.mark.parametrize(
    "defect", ["dependency", "missing-export", "extra-export", "debug-runtime", "x86"]
)
def test_pe_inspection_rejects_wrong_dependencies_exports_and_architecture(
    windows_tools, tmp_path, monkeypatch, defect
):
    """Release inspection rejects foreign DLLs, ABI drift, debug CRT, and 32-bit code."""
    library = tmp_path / "tensoracle-2.dll"
    library.write_bytes(b"MZ")
    dependencies = ["KERNEL32.dll", "nvinfer_11.dll", "VCRUNTIME140.dll"]
    exports = ["tensoracle_get_version", "tensoracle_compare_outputs"]
    machine = "8664 machine (x64)"
    if defect == "dependency":
        dependencies.append("cudart64_13.dll")
    elif defect == "debug-runtime":
        dependencies.append("VCRUNTIME140D.dll")
    elif defect == "missing-export":
        exports.pop()
    elif defect == "extra-export":
        exports.append("private_implementation")
    else:
        machine = "14C machine (x86)"

    def dumpbin(command, **kwargs):
        if "/dependents" in command:
            return "\n".join("    " + name for name in dependencies)
        if "/headers" in command:
            return machine
        return "\n".join(f" {i} {i:X} 00001000 {name}" for i, name in enumerate(exports, 1))

    monkeypatch.setattr(windows_tools.subprocess, "check_output", dumpbin)
    with pytest.raises(AssertionError):
        windows_tools.inspect_pe(library, {"tensoracle_get_version", "tensoracle_compare_outputs"})


def test_pe_inspection_accepts_the_header_declared_c_abi(windows_tools, tmp_path, monkeypatch):
    """The DLL exports exactly the C header's operations and uses the supported system CRT."""
    library = tmp_path / "tensoracle-2.dll"
    library.write_bytes(b"MZ")
    responses = {
        "/headers": "8664 machine (x64)",
        "/dependents": "    KERNEL32.dll\n    nvinfer_11.dll\n    MSVCP140.dll\n",
        "/exports": "  1 0 00001000 tensoracle_get_version\n",
    }
    monkeypatch.setattr(
        windows_tools.subprocess,
        "check_output",
        lambda command, **kwargs: responses[command[2]],
    )
    record = windows_tools.inspect_pe(library, {"tensoracle_get_version"})
    assert record["exports"] == ["tensoracle_get_version"]
    assert "nvinfer_11.dll" in record["dependencies"]


def test_binding_pe_accepts_nanobind_exports(windows_tools, tmp_path, monkeypatch):
    """The Python binding can export nanobind support symbols alongside its module initializer."""
    binding = tmp_path / "_native.pyd"
    binding.write_bytes(b"MZ")
    responses = {
        "/headers": "8664 machine (x64)",
        "/dependents": "    python3.dll\n    tensoracle-2.dll\n    VCRUNTIME140.dll\n",
        "/exports": "  1 0 00001000 PyInit__native\n  2 1 00001010 ?restore@python_error@nanobind@@QEAAXXZ\n",
    }
    monkeypatch.setattr(
        windows_tools.subprocess, "check_output", lambda command, **kwargs: responses[command[2]]
    )
    assert "PyInit__native" in windows_tools.inspect_pe(binding)["exports"]


def test_combined_records_name_both_operating_systems_and_verify_inputs(release_tools, tmp_path):
    """Both SDKs have explicit OS names and share the release version and source distribution."""
    source = tmp_path / "input.tar.gz"
    source.write_bytes(b"same sdist")
    linux = {"version": "2.5.2", "url": "https://example/linux.tar.gz", "sha256": "a" * 64}
    windows = {"version": "2.5.2", "url": "https://example/windows.zip", "sha256": "b" * 64}
    (tmp_path / "sdk-release.json").write_text(json.dumps({"linux": linux}))
    manifest = {
        "source_commit": "original",
        "conan_recipe_update": {"linux": linux},
        "artifacts": {},
    }
    record = {
        "platform": "windows-x86_64",
        "sdist_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "sdk_release": windows,
        "artifacts": {"tensoracle-sdk-2.5.2-windows-x86_64.zip": {"sha256": "b" * 64}},
    }
    release_tools.merge_windows_record(tmp_path, manifest, record, source)
    release = json.loads((tmp_path / "sdk-release.json").read_text())
    assert set(release) == {"linux", "windows"}
    assert release["linux"] == linux
    assert release["windows"] == windows
    assert manifest["source_commit"] == "original"
    assert manifest["windows"] == record
    assert manifest["conan_recipe_update"]["windows"] == windows
    record["sdist_sha256"] = "0" * 64
    with pytest.raises(AssertionError, match="sdist"):
        release_tools.merge_windows_record(tmp_path, manifest, record, source)
    record["sdist_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    record["sdk_release"]["version"] = "2.6.0"
    with pytest.raises(AssertionError, match="version"):
        release_tools.merge_windows_record(tmp_path, manifest, record, source)


@pytest.mark.parametrize("previous", [False, True], ids=["no-headers", "previous-headers"])
def test_windows_runtime_stages_headers_and_collects_the_abi_record(
    release_tools, tmp_path, monkeypatch, previous
):
    """The WSL command stages optional headers and preserves the native ABI result in both records."""
    output = tmp_path / "release"
    output.mkdir()
    sdist = output / "tensoracle-2.9.0.tar.gz"
    with tarfile.open(sdist, "w:gz") as archive:
        info = tarfile.TarInfo("tensoracle-2.9.0/PKG-INFO")
        archive.addfile(info, io.BytesIO())
    directory = tmp_path / "windows"
    (directory / "input").mkdir(parents=True)
    (directory / "output").mkdir()
    release = {"version": "2.9.0", "sha256": "a" * 64}
    native = {
        "sdist_sha256": hashlib.sha256(sdist.read_bytes()).hexdigest(),
        "sdk_release": release,
    }
    (directory / "output/windows-inputs.json").write_text(json.dumps(native))
    (output / "inputs.json").write_text(
        json.dumps({"windows": native, "conan_recipe_update": {"windows": release}})
    )
    headers = tmp_path / "previous/include"
    (headers / "tensoracle").mkdir(parents=True)
    (headers / "tensoracle/tensoracle.h").write_text("previous C ABI")
    (headers / "tensoracle/builder.hpp").write_text("previous C++ API")
    abi = {"executed": previous, "runtime_outputs": ["previous consumer output"]}
    result = {
        "sdk_sha256": release["sha256"],
        "sdist_sha256": native["sdist_sha256"],
        "previous_minor_abi": abi,
    }
    invocations = []

    def windows_process(command, **kwargs):
        assert command == ["/mnt/c/Windows/System32/cmd.exe", "/d", "/c", "runtime.cmd"]
        assert kwargs["cwd"] == directory
        configuration = json.loads((directory / "runtime.json").read_text())
        assert configuration["tensorrt_root"] == r"C:\TensorRT\bin"
        if previous:
            staged = directory / configuration["previous_headers"]
            assert not Path(configuration["previous_headers"]).is_absolute()
            assert (staged / "tensoracle/tensoracle.h").read_text() == "previous C ABI"
            assert (staged / "tensoracle/builder.hpp").read_text() == "previous C++ API"
        else:
            assert configuration.get("previous_headers") is None
        invocations.append(command)
        (directory / "output/windows-sdk-runtime.json").write_text(json.dumps(result))
        return subprocess.CompletedProcess(command, 0)

    # Substitute the Windows mount and process boundary, keeping staging and JSON I/O real.
    monkeypatch.setattr(
        release_tools, "Path", lambda value: tmp_path if value == "/mnt/c" else Path(value)
    )
    monkeypatch.setattr(release_tools.subprocess, "run", windows_process)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    arguments = [
        "--out-dir",
        str(output),
        "--windows-work-dir",
        str(directory),
        "--tensorrt-root",
        r"C:\TensorRT\bin",
        "--tensorrt-note",
        "host runtime",
    ]
    if previous:
        arguments.extend(["--previous-headers", str(headers)])
    release_tools.windows_sdk_runtime(arguments)

    assert len(invocations) == 1
    assert json.loads((output / "windows-sdk-runtime.json").read_text()) == result
    manifest = json.loads((output / "inputs.json").read_text())
    assert manifest["windows"]["sdk_runtime"]["previous_minor_abi"] == abi


@pytest.fixture
def windows_runtime_input(windows_tools, tmp_path, monkeypatch):
    """Supply a release sdist and SDK; substitute only native tool and executable processes."""
    output = tmp_path / "output"
    output.mkdir()
    sdk = output / "tensoracle-sdk-2.9.0-windows-x86_64.zip"
    with zipfile.ZipFile(sdk, "w") as archive:
        archive.writestr("tensoracle/cpp/bin/tensoracle-2.dll", b"new SDK DLL")
        archive.writestr("tensoracle/cpp/include/tensoracle/tensoracle.h", "new header")
        archive.writestr(
            "tensoracle/cpp/lib/cmake/tensoracle/tensoracleConfig.cmake",
            "add_library(tensoracle::tensoracle INTERFACE IMPORTED)\n"
            "set_target_properties(tensoracle::tensoracle PROPERTIES "
            'INTERFACE_INCLUDE_DIRECTORIES "${CMAKE_CURRENT_LIST_DIR}/../../../include")\n'
            "function(tensoracle_find_cuda)\n"
            "add_library(tensoracle_cuda_driver INTERFACE IMPORTED)\nendfunction()\n",
        )
        archive.writestr(
            "tensoracle/cpp/lib/cmake/tensoracle/tensoracleConfigVersion.cmake",
            'set(PACKAGE_VERSION "2.9.0")\nset(PACKAGE_VERSION_COMPATIBLE TRUE)\n',
        )
    headers = tmp_path / "previous/include"
    (headers / "tensoracle").mkdir(parents=True)
    for name in ("tensoracle.h", "tensoracle.hpp", "builder.hpp"):
        (headers / "tensoracle" / name).write_text("previous header")
    nodes = {
        name: {"name": name, "package_folder": str(Path(shutil.which(name)).resolve().parent)}
        for name in ("cmake", "ninja")
    }
    nodes.update(
        {
            name: {"name": name, "package_folder": str(tmp_path / name)}
            for name in ("tensorrt", "cuda-toolkit")
        }
    )
    sdist = tmp_path / "tensoracle-2.9.0.tar.gz"
    files = dict.fromkeys(
        (
            "build_backend.py",
            "cpp/conan.lock",
            "cpp/conan/profiles/tools",
            "cpp/conan/profiles/windows-msvc194",
            "cpp/conan/recipes/tensorrt/conanfile.py",
            "cpp/conan/recipes/cuda-toolkit/conanfile.py",
        ),
        "",
    )
    files["pyproject.toml"] = "[build-system]\nrequires = []\n"
    files["cpp/conan/prepare.py"] = (
        "import os\n"
        "def install(output, **kwargs):\n"
        f"    return {{'graph': {{'nodes': {nodes!r}}}}}\n"
        "def environment(output):\n"
        "    return dict(os.environ)\n"
    )
    with tarfile.open(sdist, "w:gz") as archive:
        for name, contents in files.items():
            data = contents.encode()
            info = tarfile.TarInfo("tensoracle-2.9.0/" + name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    manifest = {
        "sdk_release": {"sha256": windows_tools.digest(sdk)},
        "sdist_sha256": windows_tools.digest(sdist),
        "sdk_acquisition": {"executed": False, "reason": "checked after publication"},
    }
    (output / "windows-inputs.json").write_text(json.dumps(manifest))
    runtime = tmp_path / "host-runtime"
    runtime.mkdir()
    state = SimpleNamespace(
        work=tmp_path / "work",
        output=output,
        headers=headers,
        calls=[],
        previous=False,
        failure=None,
        source=None,
        build=None,
        prefix=None,
        runtime=runtime,
    )

    real_run = subprocess.run

    def native_process(command, **kwargs):
        state.calls.append(command)
        if "-S" in command:
            source = Path(command[command.index("-S") + 1])
            state.source = source
            state.build = Path(command[command.index("-B") + 1])
            state.prefix = Path(
                next(
                    item.split("=", 1)[1]
                    for item in command
                    if item.startswith("-DCMAKE_INSTALL_PREFIX=")
                )
            )
            # Configure with real CMake on Linux, then inspect the compiler inputs.
            # MSVC compilation, installation, and Windows execution remain external stubs.
            result = real_run([*command, "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON"], **kwargs)
            commands = json.loads((state.build / "compile_commands.json").read_text())
            targets = {
                Path(item["output"]).parts[1].removesuffix(".dir"): item for item in commands
            }
            if state.previous:
                assert f"-DPREVIOUS_HEADERS={headers.resolve()}" in command
                for target, filename in (
                    ("abi_old", "abi.c"),
                    ("consumer_old", "sdk_consumer.cpp"),
                ):
                    entry = targets[target]
                    assert Path(entry["file"]).name == filename
                    assert entry["command"].index(str(headers)) < entry["command"].index(
                        str(state.prefix / "tensoracle/cpp")
                    )
            else:
                assert not any(item.startswith("-DPREVIOUS_HEADERS=") for item in command)
                assert not {"abi_old", "consumer_old"} & targets.keys()
            return result
        elif "--install" in command:
            (state.prefix / "bin").mkdir()
            for name in ("abi", "version", "consumer", "abi_old", "consumer_old"):
                (state.prefix / "bin" / (name + ".exe")).write_bytes(name.encode())
        elif command[0].endswith(".exe"):
            assert not state.source.exists() and not state.build.exists()
            executable = Path(command[0])
            assert executable.is_file()
            if executable.stem == state.failure:
                raise subprocess.CalledProcessError(1, command, "", "old consumer failed")
            prefix = executable.parents[1]
            dll = prefix / "tensoracle/cpp/bin/tensoracle-2.dll"
            if state.failure == "foreign-dll" and executable.stem == "consumer_old":
                dll = tmp_path / "foreign/tensoracle-2.dll"
            output = (
                "TENSORRT 11.2.1\nBUILD_CALLS "
                + (command[2] if len(command) > 2 else "0")
                + f"\nMAP {dll}\nMAP {runtime / 'nvinfer_11.dll'}\n"
            )
            return subprocess.CompletedProcess(command, 0, output, "")
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(windows_tools.common.subprocess, "run", native_process)
    monkeypatch.setenv("SystemRoot", str(tmp_path / "Windows"))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(
        sys,
        "argv",
        ["windows_distributions.py", "runtime", "--input", str(tmp_path / "runtime.json")],
    )
    state.configuration = {
        "out_dir": str(output),
        "work_dir": str(state.work),
        "sdist": str(sdist),
        "tensorrt_root": str(runtime),
        "tensorrt_note": "host runtime",
    }
    return state


@pytest.mark.parametrize("previous", [False, True], ids=["no-headers", "previous-headers"])
def test_native_windows_runtime_records_previous_consumer_execution(
    windows_tools, windows_runtime_input, tmp_path, previous
):
    """The native JSON entry point runs old consumers after relocation or records missing input."""
    state = windows_runtime_input
    state.previous = previous
    if previous:
        state.configuration["previous_headers"] = str(state.headers)
    (tmp_path / "runtime.json").write_text(json.dumps(state.configuration))
    windows_tools.main()

    result = json.loads((state.output / "windows-sdk-runtime.json").read_text())
    assert json.loads((state.output / "windows-inputs.json").read_text())["sdk_runtime"] == result
    abi = result["previous_minor_abi"]
    assert abi["executed"] is previous
    executables = [Path(call[0]).stem for call in state.calls if call[0].endswith(".exe")]
    if previous:
        assert abi["previous_headers"] == str(state.headers.resolve())
        assert abi["abi"]["exit"] == 0
        assert len(abi["runtime_outputs"]) == 1
        assert "BUILD_CALLS 0" in abi["runtime_outputs"][0]
        assert executables == ["abi", "version", "abi_old", "consumer", "consumer", "consumer_old"]
    else:
        assert "header" in abi["reason"].lower() and "supplied" in abi["reason"].lower()
        assert "first Windows SDK" not in abi["reason"]
        assert executables == ["abi", "version", "consumer", "consumer"]


@pytest.mark.parametrize("failure", ["abi_old", "consumer_old", "foreign-dll"])
def test_native_windows_runtime_rejects_failed_or_wrongly_loaded_old_consumers(
    windows_tools, windows_runtime_input, tmp_path, failure
):
    """Old consumer failures and loading another SDK's DLL cannot produce a successful record."""
    state = windows_runtime_input
    state.previous = True
    state.failure = failure
    state.configuration["previous_headers"] = str(state.headers)
    (tmp_path / "runtime.json").write_text(json.dumps(state.configuration))
    expected_error = AssertionError if failure == "foreign-dll" else subprocess.CalledProcessError
    with pytest.raises(expected_error):
        windows_tools.main()
    assert any(
        Path(call[0]).stem == ("consumer_old" if failure == "foreign-dll" else failure)
        for call in state.calls
    )
    assert not (state.output / "windows-sdk-runtime.json").exists()
    assert "sdk_runtime" not in json.loads((state.output / "windows-inputs.json").read_text())


@pytest.mark.parametrize("header", ["tensoracle.h", "builder.hpp"])
def test_native_windows_runtime_rejects_missing_previous_headers(
    windows_tools, windows_runtime_input, tmp_path, header
):
    """A missing old consumer header must fail instead of falling back to the new SDK's header."""
    state = windows_runtime_input
    state.previous = True
    state.configuration["previous_headers"] = str(state.headers)
    (state.headers / "tensoracle" / header).unlink()
    (tmp_path / "runtime.json").write_text(json.dumps(state.configuration))
    with pytest.raises(AssertionError, match="Previous minor SDK header is missing"):
        windows_tools.main()
    assert not any("-S" in call for call in state.calls)
    assert not (state.output / "windows-sdk-runtime.json").exists()
