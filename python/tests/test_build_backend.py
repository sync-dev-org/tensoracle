"""Exercise PEP 517 hooks in separate processes with the real Conan preparation."""

import json
import os
import shutil
import subprocess
import sys
import uuid
import zipfile

import pytest
from packaging.requirements import Requirement

from native_build import PROJECT, ROOT, preparation


@pytest.fixture
def backend_project(tmp_path):
    repository = tmp_path / "repository"
    project = repository / "python"
    project.mkdir(parents=True)
    for name in ("README.md", "LICENSE", ".gitignore", "mkdocs.yml"):
        shutil.copyfile(ROOT / name, repository / name)
    for name in ("docs", "examples"):
        (repository / name).mkdir()
    shutil.copytree(
        ROOT / "cpp",
        repository / "cpp",
        ignore=shutil.ignore_patterns("__pycache__", "CMakeUserPresets.json"),
    )
    for name in ("pyproject.toml", "uv.lock", "tach.toml", "build_backend.py"):
        shutil.copyfile(PROJECT / name, project / name)
    (project / "src/tensoracle").mkdir(parents=True)
    (project / "src/tensoracle/__init__.py").write_text("", encoding="utf-8")
    (project / "tests").mkdir()
    (project / "bindings.cpp").write_text("fixture source\n", encoding="utf-8")
    (project / "cubin_bindings.cpp").write_text("", encoding="utf-8")
    (project / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.26)\n"
        "project(backend_fixture LANGUAGES NONE)\n"
        "find_package(nlohmann_json CONFIG REQUIRED)\n"
        "install(FILES bindings.cpp DESTINATION tensoracle)\n",
        encoding="utf-8",
    )
    log = tmp_path / "installs.jsonl"
    launcher = tmp_path / "conan.py"
    launcher.write_text(
        "import json, subprocess, sys\n"
        "from pathlib import Path\n"
        "if sys.argv[1] == 'install':\n"
        f"    with Path({str(log)!r}).open('a') as output:\n"
        "        output.write(json.dumps(sys.argv[1:]) + '\\n')\n"
        f"sys.exit(subprocess.call([{preparation()['cli']()!r}, *sys.argv[1:]]))\n",
        encoding="utf-8",
    )
    executable = tmp_path / ("conan.cmd" if sys.platform == "win32" else "conan")
    if sys.platform == "win32":
        executable.write_text(f'@echo off\n"{sys.executable}" "{launcher}" %*\n')
    else:
        executable.write_text(f"#!{sys.executable}\n" + launcher.read_text())
        executable.chmod(0o755)
    environment = {
        **os.environ,
        "TENSORACLE_CONAN_EXECUTABLE": str(executable),
        "TENSORACLE_CONAN_OFFLINE": "ON",
    }

    def invoke(name, *arguments, inspect_environment=False):
        result_file = tmp_path / f"result-{uuid.uuid4().hex}.json"
        result = subprocess.run(
            [
                "uv",
                "run",
                "--no-project",
                "--with",
                "scikit-build-core",
                "--with",
                "setuptools-scm",
                "--python",
                sys.executable,
                "python",
                "-c",
                """
import build_backend, json, os, sys
from pathlib import Path

hook = getattr(build_backend, sys.argv[1])
arguments = json.loads(sys.argv[2])
if json.loads(sys.argv[4]):
    before = os.environ.get("SKBUILD_WHEEL_CMAKE")
    try:
        result = {"value": hook(*arguments), "error": None}
    except BaseException as error:
        result = {"value": None, "error": type(error).__name__}
    result.update(before=before, after=os.environ.get("SKBUILD_WHEEL_CMAKE"))
else:
    result = hook(*arguments)
Path(sys.argv[3]).write_text(json.dumps(result))
""",
                name,
                json.dumps(arguments),
                str(result_file),
                json.dumps(inspect_environment),
            ],
            cwd=project,
            env=environment,
            capture_output=True,
            text=True,
            check=False,
            timeout=90,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        return json.loads(result_file.read_text())

    return project, environment, log, invoke


@pytest.mark.req("SP-TENSORACLE-063")
@pytest.mark.parametrize("kind", ["wheel", "editable"])
def test_requirements_do_not_install_conan_dependencies(backend_project, kind):
    """Querying Python build dependencies does not install native dependencies."""
    _, _, log, invoke = backend_project
    requirements = invoke(f"get_requires_for_build_{kind}")
    assert "setuptools-scm" in {Requirement(value).name for value in requirements}
    assert not log.exists()


@pytest.mark.req("SP-TENSORACLE-063")
@pytest.mark.parametrize("kind", ["wheel", "editable"])
def test_requirements_do_not_request_python_cmake_or_ninja_with_cmake_enabled(
    backend_project, kind
):
    """Native tool requirements stay empty even when the caller enables CMake."""
    _, environment, _, invoke = backend_project
    environment["SKBUILD_WHEEL_CMAKE"] = "true"
    requirements = invoke(
        f"get_requires_for_build_{kind}",
        {"cmake.version": ">=99", "ninja.version": ">=99"},
    )
    assert not any(value.startswith(("cmake", "ninja")) for value in requirements)


@pytest.mark.req("SP-TENSORACLE-063")
@pytest.mark.parametrize("kind", ["wheel", "editable"])
@pytest.mark.parametrize("previous", [None, "true", "false"])
@pytest.mark.parametrize("fails", [False, True])
def test_requirements_restore_the_callers_cmake_setting(backend_project, kind, previous, fails):
    """A successful or failed requirements query preserves the caller's environment."""
    _, environment, _, invoke = backend_project
    if previous is None:
        environment.pop("SKBUILD_WHEEL_CMAKE", None)
    else:
        environment["SKBUILD_WHEEL_CMAKE"] = previous
    settings = {"cmake.version": "not-a-version"} if fails else None
    result = invoke(f"get_requires_for_build_{kind}", settings, inspect_environment=True)
    assert (result["error"] is not None) == fails
    assert result["before"] == result["after"] == previous


@pytest.mark.req("SP-TENSORACLE-063")
@pytest.mark.parametrize("kind", ["wheel", "editable"])
def test_one_build_prepares_conan_once_across_separate_hook_processes(
    backend_project, tmp_path, kind
):
    """Each wheel or editable build installs native tools once across separate hook processes."""
    project, environment, log, invoke = backend_project
    environment["SKBUILD_WHEEL_CMAKE"] = "true"
    requirements = invoke(f"get_requires_for_build_{kind}")
    assert not any(value.split(">=")[0] in ("cmake", "ninja") for value in requirements)
    for build_number in range(2):
        output = tmp_path / f"dist-{build_number}"
        wheel = invoke(f"build_{kind}", str(output))
        with zipfile.ZipFile(output / wheel) as archive:
            assert archive.read("tensoracle/bindings.cpp") == b"fixture source\n"
        invoke(f"get_requires_for_build_{kind}")
        commands = [json.loads(line) for line in log.read_text().splitlines()]
        assert len(commands) == build_number + 1
        assert all("tools.cmake.cmaketoolchain:user_presets=" in command for command in commands)
    assert not (project.parent / "cpp/CMakeUserPresets.json").exists()
