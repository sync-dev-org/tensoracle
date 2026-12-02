"""The CMake plugin helper locates the platform's standard TensorRT library."""

import os
import subprocess
from pathlib import Path

import pytest

from native_build import prepare_native


@pytest.mark.req("SP-TENSORACLE-004")
@pytest.mark.req("SP-TENSORACLE-015")
@pytest.mark.skipif(os.name == "nt", reason="The pthread link check uses a Unix C++ toolchain")
@pytest.mark.parametrize("windows", [False, True], ids=["linux", "windows"])
@pytest.mark.parametrize("target_kind", ["plugin", "static-library"])
def test_cubin_targets_link_platform_threads(tmp_path, windows, target_kind):
    """Linux plugins and static library consumers link threads; Windows needs no package."""
    project = Path(__file__).resolve().parents[1]
    root = project.parent if project.name == "python" else project
    sdk = tmp_path / "sdk"
    (sdk / "include").mkdir(parents=True)
    (sdk / "include/NvInfer.h").touch()
    (sdk / "lib").mkdir()
    (sdk / "lib" / ("nvinfer_11.lib" if windows else "libnvinfer.so")).touch()
    cuda = tmp_path / "cuda"
    (cuda / "include").mkdir(parents=True)
    (cuda / "include/cuda.h").touch()
    driver = cuda / ("lib/x64/cuda.lib" if windows else "lib/libcuda.so")
    driver.parent.mkdir(parents=True)
    driver.touch()
    (tmp_path / "plugin.cpp").touch()
    (tmp_path / "bundle.cpp").touch()
    platform = (
        'set(WIN32 TRUE)\nset(CMAKE_FIND_LIBRARY_PREFIXES "")\n'
        'set(CMAKE_FIND_LIBRARY_SUFFIXES ".lib")\n'
        "set(CMAKE_DISABLE_FIND_PACKAGE_Threads TRUE)\n"
        if windows
        else "set(WIN32 FALSE)\n"
        # Model a libc that requires explicit thread linkage, even on glibc >= 2.34.
        'set(CMAKE_HAVE_LIBC_PTHREAD FALSE CACHE BOOL "" FORCE)\n'
        "set(THREADS_PREFER_PTHREAD_FLAG TRUE)\n"
    )
    target = (
        f'include("{root.as_posix()}/cpp/cmake/TensoracleCubinPlugin.cmake")\n'
        "tensoracle_add_cubin_plugin(TARGET check_threads\n"
        '  TENSORRT_ROOT "${TENSORRT_ROOT}" BUNDLE_ROOT "${CMAKE_CURRENT_SOURCE_DIR}"\n'
        '  SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/plugin.cpp")\n'
        if target_kind == "plugin"
        else 'set(BUILD_TESTING OFF CACHE BOOL "" FORCE)\n'
        f'add_subdirectory("{root.as_posix()}/cpp" cpp)\n'
        "add_executable(check_threads plugin.cpp)\n"
        "target_link_libraries(check_threads PRIVATE tensoracle_cubin)\n"
    )
    # The source library uses the parent's toolchain. Prepare it before project(),
    # and resolve the Linux packages before simulating WIN32 for the thread check.
    dependencies = (
        f'include("{root.as_posix()}/cpp/cmake/TensoracleDependencies.cmake")\n'
        if target_kind == "static-library"
        else ""
    )
    (tmp_path / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.20)\n"
        + "project(check_threads LANGUAGES CXX)\n"
        + dependencies
        + platform
        + target,
        encoding="utf-8",
    )
    build = tmp_path / "build"
    toolchain = [prepare_native(build)] if target_kind == "static-library" else []
    result = subprocess.run(
        [
            "cmake",
            "-S",
            str(tmp_path),
            "-B",
            str(build),
            "-G",
            "Unix Makefiles",
            "-DCMAKE_BUILD_TYPE=Release",
            *toolchain,
            f"-DTENSORRT_ROOT={sdk}",
            f"-DCUDAToolkit_ROOT={cuda}",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=45,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    link = (build / "CMakeFiles/check_threads.dir/link.txt").read_text(encoding="utf-8")
    assert ("-pthread" in link.split()) is not windows, link


@pytest.mark.req("SP-TENSORACLE-004")
@pytest.mark.req("SP-TENSORACLE-015")
@pytest.mark.req("SP-TENSORACLE-038")
@pytest.mark.req("SP-TENSORACLE-077")
@pytest.mark.parametrize("windows", [False, True], ids=["linux-sdk", "windows-sdk"])
@pytest.mark.parametrize("root_in_environment", [False, True], ids=["cmake-root", "env-root"])
@pytest.mark.parametrize("library_type", [None, "SHARED", "STATIC", "OBJECT"])
def test_plugin_helper_finds_standard_tensorrt_library(
    tmp_path, windows, root_in_environment, library_type
):
    """The plugin finds TensorRT and wheel CUDA inputs without a complete OS toolkit."""
    project = Path(__file__).resolve().parents[1]
    root = project.parent if project.name == "python" else project
    sdk = tmp_path / "TensorRT SDK"
    (sdk / "include").mkdir(parents=True)
    (sdk / "include/NvInfer.h").touch()
    (sdk / "lib").mkdir()
    library = sdk / "lib" / ("nvinfer_11.lib" if windows else "libnvinfer.so")
    library.touch()
    cuda = tmp_path / "wheel site-packages/nvidia/cu13"
    (cuda / "include").mkdir(parents=True)
    (cuda / "include/cuda.h").touch()
    driver = cuda / ("lib/x64/cuda.lib" if windows else "lib/libcuda.so")
    driver.parent.mkdir(parents=True)
    driver.touch()
    (tmp_path / "plugin.cpp").touch()
    (tmp_path / "bundle.cpp").touch()
    platform = (
        'set(WIN32 TRUE)\nset(CMAKE_FIND_LIBRARY_PREFIXES "")\n'
        'set(CMAKE_FIND_LIBRARY_SUFFIXES ".lib")\n'
        if windows
        else 'set(WIN32 FALSE)\nset(CMAKE_FIND_LIBRARY_PREFIXES "lib")\n'
        'set(CMAKE_FIND_LIBRARY_SUFFIXES ".so")\n'
    )
    (tmp_path / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.20)\n"
        "project(check_sdk LANGUAGES CXX)\n"
        + platform
        # A consumer's existing CUDA target must not conflict with tensoracle's helper.
        + "add_library(CUDA::cuda_driver INTERFACE IMPORTED)\n"
        + f'include("{root.as_posix()}/cpp/cmake/TensoracleCubinPlugin.cmake")\n'
        + "tensoracle_add_cubin_plugin(TARGET check_sdk\n"
        + (f"  TYPE {library_type}\n" if library_type else "")
        + '  TENSORRT_ROOT "${SDK_ROOT}" BUNDLE_ROOT "${CMAKE_CURRENT_SOURCE_DIR}"\n'
        '  SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/plugin.cpp")\n'
        "get_target_property(kind check_sdk TYPE)\n"
        'file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/type.txt" "${kind}")\n'
        "get_target_property(dependencies check_sdk LINK_LIBRARIES)\n"
        'file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/libraries.txt" "${dependencies}")\n'
        "foreach(dependency IN LISTS dependencies)\n"
        '  if(TARGET "${dependency}")\n'
        '    get_target_property(location "${dependency}" IMPORTED_LOCATION)\n'
        '    get_target_property(headers "${dependency}" INTERFACE_INCLUDE_DIRECTORIES)\n'
        "    if(location)\n"
        '      file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/cuda.txt" "${location}\\n${headers}")\n'
        "    endif()\n"
        "  endif()\n"
        "endforeach()\n",
        encoding="utf-8",
    )
    build = tmp_path / "build with spaces"
    environment = dict(os.environ)
    arguments = []
    if root_in_environment:
        environment["CUDAToolkit_ROOT"] = str(cuda)
    else:
        environment.pop("CUDAToolkit_ROOT", None)
        arguments.append(f"-DCUDAToolkit_ROOT={cuda.as_posix()}")
    result = subprocess.run(
        [
            "cmake",
            "-S",
            str(tmp_path),
            "-B",
            str(build),
            f"-DSDK_ROOT={sdk.as_posix()}",
            *arguments,
        ],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
        timeout=45,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert (build / "type.txt").read_text() == {
        None: "SHARED_LIBRARY",
        "SHARED": "SHARED_LIBRARY",
        "STATIC": "STATIC_LIBRARY",
        "OBJECT": "OBJECT_LIBRARY",
    }[library_type]
    assert library.as_posix() in (build / "libraries.txt").read_text(encoding="utf-8").split(";")
    location, headers = (build / "cuda.txt").read_text(encoding="utf-8").splitlines()
    # Linux may prefer the installed driver; Windows uses the wheel's import library.
    assert Path(location) == driver if windows else Path(location).name == "libcuda.so"
    assert str(cuda / "include") in headers
    assert location in result.stdout
    assert not any(
        line.startswith("_tensoracle_") and ":" in line
        for line in (build / "CMakeCache.txt").read_text().splitlines()
    )


@pytest.mark.req("SP-TENSORACLE-038")
@pytest.mark.req("SP-TENSORACLE-077")
@pytest.mark.parametrize("windows", [False, True], ids=["linux-sdk", "windows-sdk"])
@pytest.mark.parametrize("reuse", ["reconfigure", "second-target"])
@pytest.mark.parametrize("missing", [None, "headers", "library"])
def test_plugin_helper_rechecks_tensorrt_root(tmp_path, windows, reuse, missing):
    """Each plugin uses its TensorRT root and rejects a root missing headers or a library."""
    root = Path(__file__).resolve().parents[2]
    sdks = [tmp_path / "first SDK", tmp_path / "second SDK"]
    library_name = "nvinfer_11.lib" if windows else "libnvinfer.so"
    for sdk in sdks:
        (sdk / "include").mkdir(parents=True)
        (sdk / "include/NvInfer.h").touch()
        (sdk / "lib").mkdir()
        (sdk / "lib" / library_name).touch()
    if missing == "headers":
        (sdks[1] / "include/NvInfer.h").unlink()
    elif missing == "library":
        (sdks[1] / "lib" / library_name).unlink()
    cuda = tmp_path / "cuda"
    (cuda / "include").mkdir(parents=True)
    (cuda / "include/cuda.h").touch()
    driver = cuda / ("lib/x64/cuda.lib" if windows else "lib/libcuda.so")
    driver.parent.mkdir(parents=True)
    driver.touch()
    (tmp_path / "plugin.cpp").touch()
    (tmp_path / "bundle.cpp").touch()
    platform = (
        'set(WIN32 TRUE)\nset(CMAKE_FIND_LIBRARY_PREFIXES "")\n'
        'set(CMAKE_FIND_LIBRARY_SUFFIXES ".lib")\n'
        if windows
        else 'set(WIN32 FALSE)\nset(CMAKE_FIND_LIBRARY_PREFIXES "lib")\n'
        'set(CMAKE_FIND_LIBRARY_SUFFIXES ".so")\n'
    )
    (tmp_path / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.20)\n"
        "project(check_roots LANGUAGES CXX)\n"
        + platform
        + f'include("{root.as_posix()}/cpp/cmake/TensoracleCubinPlugin.cmake")\n'
        'tensoracle_add_cubin_plugin(TARGET first TENSORRT_ROOT "${SDK_ROOT}"\n'
        '  BUNDLE_ROOT "${CMAKE_CURRENT_SOURCE_DIR}"\n'
        '  SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/plugin.cpp")\n'
        "set(selected first)\n"
        "if(SECOND_SDK_ROOT)\n"
        '  tensoracle_add_cubin_plugin(TARGET second TENSORRT_ROOT "${SECOND_SDK_ROOT}"\n'
        '    BUNDLE_ROOT "${CMAKE_CURRENT_SOURCE_DIR}"\n'
        '    SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/plugin.cpp")\n'
        "  set(selected second)\n"
        "endif()\n"
        "get_target_property(headers ${selected} INCLUDE_DIRECTORIES)\n"
        "get_target_property(libraries ${selected} LINK_LIBRARIES)\n"
        'file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/headers.txt" "${headers}")\n'
        'file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/libraries.txt" "${libraries}")\n',
        encoding="utf-8",
    )
    build = tmp_path / "build"
    command = [
        "cmake",
        "-S",
        str(tmp_path),
        "-B",
        str(build),
        f"-DCUDAToolkit_ROOT={cuda.as_posix()}",
        f"-DSDK_ROOT={sdks[0].as_posix()}",
    ]
    first = subprocess.run(command, capture_output=True, text=True, check=False, timeout=45)
    assert first.returncode == 0, first.stdout + first.stderr
    assert (sdks[0] / "include").as_posix() in (build / "headers.txt").read_text().split(";")
    assert (sdks[0] / "lib" / library_name).as_posix() in (
        build / "libraries.txt"
    ).read_text().split(";")

    argument = "SDK_ROOT" if reuse == "reconfigure" else "SECOND_SDK_ROOT"
    # Older helper versions left these entries in an existing build directory.
    cached = (
        [
            f"-DTENSORACLE_NVINFER_INCLUDE:PATH={(sdks[0] / 'include').as_posix()}",
            f"-DTENSORACLE_NVINFER_LIBRARY:FILEPATH={(sdks[0] / 'lib' / library_name).as_posix()}",
        ]
        if reuse == "reconfigure"
        else []
    )
    second = subprocess.run(
        [*command, *cached, f"-D{argument}={sdks[1].as_posix()}"],
        capture_output=True,
        text=True,
        check=False,
        timeout=45,
    )
    if missing:
        assert second.returncode != 0, second.stdout + second.stderr
        assert ("NvInfer.h" if missing == "headers" else "nvinfer") in second.stderr
    else:
        assert second.returncode == 0, second.stdout + second.stderr
        headers = (build / "headers.txt").read_text().split(";")
        libraries = (build / "libraries.txt").read_text().split(";")
        assert (sdks[1] / "include").as_posix() in headers
        assert (sdks[0] / "include").as_posix() not in headers
        assert (sdks[1] / "lib" / library_name).as_posix() in libraries
        assert (sdks[0] / "lib" / library_name).as_posix() not in libraries


@pytest.mark.req("SP-TENSORACLE-038")
def test_plugin_build_reports_missing_cuda_inputs(tmp_path):
    """Missing CUDA headers identify the searched root and the Conan root configuration."""
    project = Path(__file__).resolve().parents[1]
    root = project.parent if project.name == "python" else project
    sdk = tmp_path / "sdk"
    (sdk / "include").mkdir(parents=True)
    (sdk / "include/NvInfer.h").touch()
    missing = tmp_path / "absent-cuda"
    build = tmp_path / "build"
    result = subprocess.run(
        [
            "cmake",
            "-S",
            str(root / "cpp"),
            "-B",
            str(build),
            prepare_native(build),
            "-DCMAKE_BUILD_TYPE=Release",
            f"-DTENSORRT_ROOT={sdk}",
            f"-DCUDAToolkit_ROOT={missing}",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=45,
    )
    assert result.returncode != 0
    message = result.stdout + result.stderr
    assert str(missing / "include") in message
    assert "cuda.h" in message
    assert "cuda-toolkit/13.2.2" in message
    assert "CUDAToolkit_ROOT" in message
