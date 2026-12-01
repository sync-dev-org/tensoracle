"""Keep imports and literal includes within the adopted module boundaries."""

import re
import shutil
import subprocess
import tomllib
from dataclasses import dataclass
from fnmatch import fnmatchcase
from importlib.util import find_spec
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT.parent if PROJECT.name == "python" else PROJECT
RULES = Path(__file__).with_name("module_boundaries.toml")
SUFFIXES = {".c", ".cc", ".cpp", ".cxx", ".h", ".hpp", ".inc"}

# Consume comments and literals without treating examples as directives.
TOKENS = re.compile(
    r"//[^\n]*|/\*[\s\S]*?\*/"
    r'|R"(?P<delimiter>[^ ()\\\t\r\n]{0,16})\([\s\S]*?\)(?P=delimiter)"'
    r'|(?P<quoted>"(?:\\.|[^"\\])*")|\'(?:\\.|[^\'\\])*\'',
    re.MULTILINE,
)
INCLUDE = re.compile(r'^[ \t]*#[ \t]*include[ \t]*([<"])([^>"\n]+)[>"]', re.MULTILINE)


@dataclass(frozen=True, order=True)
class Include:
    source: str
    line: int
    target: str


def read_rules():
    return tomllib.loads(RULES.read_text(encoding="utf-8"))


def matches(path, patterns):
    return any(fnmatchcase(path, pattern) for pattern in patterns)


def include_text(text):
    """Keep quoted header operands, masking other literals and comments in place."""
    pieces, end, current_line = [], 0, ""
    for match in TOKENS.finditer(text):
        between = text[end : match.start()]
        pieces.append(between)
        current_line = (current_line + between).rsplit("\n", 1)[-1]
        if match["quoted"] and re.fullmatch(r"[ \t]*#[ \t]*include[ \t]*", current_line):
            value = match[0]
        else:
            value = re.sub(r"[^\n]", " ", match[0])
        pieces.append(value)
        current_line = (current_line + value).rsplit("\n", 1)[-1]
        end = match.end()
    return "".join(pieces) + text[end:]


def find_cycle(edges):
    """Return a path through a cycle, including the closing vertex."""
    graph = {}
    for source, target in sorted(edges):
        graph.setdefault(source, []).append(target)
    done, visiting = set(), []

    def visit(node):
        if node in visiting:
            return visiting[visiting.index(node) :] + [node]
        if node in done:
            return []
        visiting.append(node)
        for target in graph.get(node, []):
            if cycle := visit(target):
                return cycle
        visiting.pop()
        done.add(node)
        return []

    for node in graph:
        if cycle := visit(node):
            return cycle
    return []


def cpp_boundary_errors(root, rules):
    """Resolve repository includes using quote-local, then build include paths."""
    root = root.resolve()
    sources = sorted(
        {
            path.resolve()
            for pattern in rules["source_globs"]
            for path in root.glob(pattern)
            if path.is_file() and path.suffix in SUFFIXES
        }
    )
    assert sources, "No C/C++ source files were checked"
    modules, verification, errors, observed = {}, set(), [], set()
    for source in sources:
        relative = source.relative_to(root).as_posix()
        owners = [
            name
            for name, module in rules["modules"].items()
            if matches(relative, module["paths"])
            and not matches(relative, module.get("exclude", []))
        ]
        test_owners = [
            name for name, paths in rules["verification"].items() if matches(relative, paths)
        ]
        assert all(name == "unowned" or name in rules["modules"] for name in test_owners)
        if test_owners:
            verification.add(relative)
        owners.extend(test_owners)
        assert len(owners) == 1, ("C/C++ file needs exactly one module", relative, owners)
        modules[relative] = owners[0]

    for source in sources:
        relative = source.relative_to(root).as_posix()
        text = include_text(source.read_text(encoding="utf-8"))
        for match in INCLUDE.finditer(text):
            quoted, header = match.groups()
            line = text.count("\n", 0, match.start()) + 1
            directories = ([source.parent] if quoted == '"' else []) + [
                root / path for path in rules["include_roots"]
            ]
            target = next(
                (
                    (directory / header).resolve()
                    for directory in directories
                    if (directory / header).is_file()
                ),
                None,
            )
            if target is None:
                if not matches(header, rules["external_headers"]) and (
                    quoted == '"' or header.startswith("tensoracle/")
                ):
                    errors.append(f"{relative}:{line}: unresolved internal include {header}")
                continue  # System and external SDK headers are outside this graph.
            target_name = target.relative_to(root).as_posix()
            assert target_name in modules, ("Include target has no module", relative, target_name)
            observed.add(Include(relative, line, target_name))

    exceptions = set()
    for exception in rules["exceptions"]:
        assert exception["requirement"] == rules["requirement"] and exception["reason"]
        exceptions.add(Include(exception["source"], exception["line"], exception["target"]))
    for unused in sorted(exceptions - observed):
        errors.append(f"unused include exception: {unused}")
    active = observed - exceptions
    module_edges = set()
    for use in sorted(active):
        origin, target = modules[use.source], modules[use.target]
        if use.target in verification and use.source not in verification:
            errors.append(
                f"{use.source}:{use.line}: production file includes verification code: {use.target}"
            )
            continue
        if origin == target or target == "unowned":
            continue
        if use.source not in verification:
            module_edges.add((origin, target))
        if use.source not in verification and target not in rules["modules"][origin]["depends_on"]:
            errors.append(f"{use.source}:{use.line}: forbidden {origin} -> {target}: {use.target}")
        elif not matches(use.target, rules["modules"][target]["public"]):
            errors.append(f"{use.source}:{use.line}: private {target} header: {use.target}")
    if cycle := find_cycle(module_edges):
        errors.append("module include cycle: " + " -> ".join(cycle))
    if cycle := find_cycle({(use.source, use.target) for use in active}):
        errors.append("file include cycle: " + " -> ".join(cycle))
    return errors


def tach_check(project):
    executable = shutil.which("tach")
    assert executable, "Install development dependencies with uv sync"
    return subprocess.run(
        [executable, "check"], cwd=project, text=True, capture_output=True, check=False, timeout=30
    )


@pytest.fixture
def python_sources(tmp_path):
    """Tach needs the generated stub to resolve the compiled module as first-party."""
    shutil.copytree(PROJECT / "src", tmp_path / "src", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(
        PROJECT / "tests", tmp_path / "tests", ignore=shutil.ignore_patterns("__pycache__")
    )
    shutil.copyfile(PROJECT / "tach.toml", tmp_path / "tach.toml")
    spec = find_spec("tensoracle._native")
    assert spec and spec.origin, "Build the binding with uv sync"
    stub = Path(spec.origin).with_name("_native.pyi")
    assert stub.is_file(), "The built binding must supply its generated _native.pyi"
    shutil.copyfile(stub, tmp_path / "src/tensoracle/_native.pyi")
    return tmp_path


@pytest.mark.req("SP-TENSORACLE-082")
def test_python_module_boundaries(python_sources):
    """Python modules use allowed dependencies and public names without cycles."""
    result = tach_check(python_sources)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.req("SP-TENSORACLE-082")
def test_cpp_module_boundaries():
    """Native modules use public headers in the allowed direction without cycles."""
    assert not (errors := cpp_boundary_errors(ROOT, read_rules())), "\n".join(errors)


def write_sources(root, files):
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


@pytest.mark.req("SP-TENSORACLE-082")
def test_cpp_public_headers_and_sha256_are_allowed(tmp_path):
    """C ABI headers and shared SHA-256 remain usable from their declared consumers."""
    write_sources(
        tmp_path,
        {
            "cpp/include/tensoracle/api.h": "#pragma once\n",
            "cpp/include/tensoracle/api.hpp": '#include "api.h"\n',
            "cpp/src/sha256.hpp": "#pragma once\n",
            "cpp/src/cache.cpp": '#include <tensoracle/api.h>\n#include "sha256.hpp"\n',
            "cpp/src/cubin_plugin.cpp": '#include "sha256.hpp"\n',
            "python/bindings.cpp": "#include <tensoracle/api.hpp>\n",
        },
    )
    assert cpp_boundary_errors(tmp_path, read_rules()) == []


@pytest.mark.req("SP-TENSORACLE-082")
@pytest.mark.parametrize(
    ("files", "failure"),
    [
        (
            {
                "bindings.cpp": "#include <tensoracle/api.h>\n",
                "cpp/include/tensoracle/api.h": "",
            },
            "forbidden native -> abi",
        ),
        (
            {
                "cpp/src/cache.cpp": '#include "../include/tensoracle/api.hpp"\n',
                "cpp/include/tensoracle/api.hpp": "",
            },
            "forbidden core -> api",
        ),
        (
            {
                "cpp/include/tensoracle/api.hpp": '#include "../../src/private.hpp"\n',
                "cpp/src/private.hpp": "",
            },
            "forbidden api -> core",
        ),
        (
            {"cpp/src/sha256.hpp": '#include "private.hpp"\n', "cpp/src/private.hpp": ""},
            "forbidden sha256 -> core",
        ),
        (
            {
                "cpp/src/first.hpp": '#include "second.hpp"\n',
                "cpp/src/second.hpp": '#include "first.hpp"\n',
            },
            "file include cycle:",
        ),
        ({"cpp/src/cache.cpp": '#include "missing.hpp"\n'}, "unresolved internal include"),
    ],
)
def test_cpp_forbidden_includes_and_file_cycles_fail(tmp_path, files, failure):
    """Reverse dependencies, same-module cycles and missing internal headers fail."""
    write_sources(tmp_path, files)
    assert any(failure in error for error in cpp_boundary_errors(tmp_path, read_rules()))


@pytest.mark.req("SP-TENSORACLE-082")
def test_cpp_module_cycles_and_private_headers_fail(tmp_path):
    """Even allowed module edges cannot form a cycle or use a private header."""
    write_sources(
        tmp_path,
        {
            "cpp/src/cache.cpp": '#include "sha256.hpp"\n',
            "cpp/src/sha256.hpp": '#include "private.hpp"\n',
            "cpp/src/private.hpp": "",
        },
    )
    rules = read_rules()
    rules["modules"]["sha256"]["depends_on"] = ["core"]
    errors = cpp_boundary_errors(tmp_path, rules)
    assert any("private core header" in error for error in errors)
    assert any("module include cycle: core -> sha256 -> core" in error for error in errors)
    assert not any("file include cycle:" in error for error in errors)


@pytest.mark.req("SP-TENSORACLE-082")
@pytest.mark.parametrize(
    ("files", "failure"),
    [
        (
            {
                "cpp/tests/abi.cpp": '#include "../src/private.hpp"\n',
                "cpp/src/private.hpp": "",
            },
            "private core header",
        ),
        (
            {
                "cpp/src/cache.cpp": '#include "../tests/test_platform.hpp"\n',
                "cpp/tests/test_platform.hpp": "",
            },
            "production file includes verification code",
        ),
        (
            {
                "cpp/src/cache.cpp": '#include "../tests/cache_probe.cpp"\n',
                "cpp/tests/cache_probe.cpp": "",
            },
            "production file includes verification code",
        ),
        (
            {
                "python/tests/cubin_io/check.cpp": '#include "../../../cpp/src/private.hpp"\n',
                "cpp/src/private.hpp": "",
            },
            "private core header",
        ),
        (
            {
                "cpp/tests/test_platform.hpp": '#include "../src/private.hpp"\n',
                "cpp/src/private.hpp": "",
            },
            "private core header",
        ),
    ],
)
def test_cpp_verification_cannot_use_another_modules_internals(tmp_path, files, failure):
    """Tests can use only their own internals, and production cannot include test code."""
    write_sources(tmp_path, files)
    assert any(failure in error for error in cpp_boundary_errors(tmp_path, read_rules()))


@pytest.mark.req("SP-TENSORACLE-082")
def test_cpp_verification_uses_own_internals_and_other_public_headers(tmp_path):
    """Core tests may use core internals and the public C++ API without adding a core dependency."""
    write_sources(
        tmp_path,
        {
            "cpp/include/tensoracle/api.h": "",
            "cpp/include/tensoracle/api.hpp": '#include "api.h"\n',
            "cpp/src/cache.hpp": "",
            "cpp/tests/cache.cpp": (
                '#include "cache.hpp"\n#include "test_platform.hpp"\n'
                "#include <tensoracle/api.hpp>\n"
            ),
            "cpp/tests/test_platform.hpp": "#include <tensoracle/api.hpp>\n",
            "cpp/tests/abi.cpp": "#include <tensoracle/api.hpp>\n",
        },
    )
    assert cpp_boundary_errors(tmp_path, read_rules()) == []


@pytest.mark.req("SP-TENSORACLE-082")
def test_cpp_exceptions_cover_one_use_and_must_remain_used(tmp_path):
    """A migration exception permits one include and fails after that include is removed."""
    files = {
        "cpp/src/cache.cpp": "#include <tensoracle/api.hpp>\n",
        "cpp/include/tensoracle/api.hpp": "",
    }
    write_sources(tmp_path, files)
    rules = read_rules()
    rules["exceptions"] = [
        {
            "source": "cpp/src/cache.cpp",
            "line": 1,
            "target": "cpp/include/tensoracle/api.hpp",
            "requirement": "SP-TENSORACLE-082",
            "reason": "Migrate the existing wrapper use",
        }
    ]
    assert cpp_boundary_errors(tmp_path, rules) == []
    write_sources(tmp_path, {"cpp/src/extra.cpp": files["cpp/src/cache.cpp"]})
    errors = cpp_boundary_errors(tmp_path, rules)
    assert len(errors) == 1 and "extra.cpp:1: forbidden core -> api" in errors[0]
    write_sources(tmp_path, {"cpp/src/cache.cpp": "", "cpp/src/extra.cpp": ""})
    assert any(
        "unused include exception" in error for error in cpp_boundary_errors(tmp_path, rules)
    )
    rules["exceptions"] = []
    assert cpp_boundary_errors(tmp_path, rules) == []


@pytest.mark.req("SP-TENSORACLE-082")
def test_cpp_comments_literals_and_conditional_includes(tmp_path):
    """Comments and raw strings do not add includes; conditional literal includes do."""
    write_sources(
        tmp_path,
        {
            "cpp/src/cache.cpp": """/*
#include <tensoracle/api.hpp>
*/
const char* example = R"example(
#include <tensoracle/api.hpp>
)example";
const char* quoted = "#include <tensoracle/api.hpp>";
// #include <tensoracle/api.hpp>
#if 0
/* prefix */ # /* directive */ include /* operand */ "../include/tensoracle/api.hpp"
#endif
""",
            "cpp/include/tensoracle/api.hpp": "",
        },
    )
    assert cpp_boundary_errors(tmp_path, read_rules()) == [
        "cpp/src/cache.cpp:10: forbidden core -> api: cpp/include/tensoracle/api.hpp"
    ]


@pytest.mark.req("SP-TENSORACLE-082")
@pytest.mark.parametrize(
    ("module", "source", "failure"),
    [
        ("bundle", "from ._native import _CacheResult\n", "not part of the public interface"),
        ("convert", "from . import _native\n", "cannot depend on"),
        ("convert", "def convert():\n    from . import _native\n", "cannot depend on"),
        (
            "convert",
            "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from . import _native\n",
            "cannot depend on",
        ),
    ],
)
def test_python_private_names_and_forbidden_imports_fail(python_sources, module, source, failure):
    """Native private names and forbidden imports fail, including function and type imports."""
    write_sources(python_sources, {f"src/tensoracle/{module}.py": source})
    result = tach_check(python_sources)
    assert result.returncode != 0
    assert failure in result.stdout + result.stderr


@pytest.mark.req("SP-TENSORACLE-082")
def test_python_module_cycles_fail(python_sources):
    """Python modules at the same layer cannot declare reciprocal imports."""
    config = python_sources / "tach.toml"
    text = config.read_text(encoding="utf-8")
    for origin, target in [("bundle", "_comparison"), ("_comparison", "bundle")]:
        text = text.replace(
            f'path = "tensoracle.{origin}"\ndepends_on = ["tensoracle._native"]',
            f'path = "tensoracle.{origin}"\ndepends_on = ["tensoracle._native", "tensoracle.{target}"]',
        )
        write_sources(python_sources, {f"src/tensoracle/{origin}.py": f"from . import {target}\n"})
    config.write_text(text, encoding="utf-8")
    result = tach_check(python_sources)
    assert result.returncode != 0
    assert "circular" in (result.stdout + result.stderr).lower()


@pytest.mark.req("SP-TENSORACLE-082")
@pytest.mark.parametrize(
    ("path", "source", "failure"),
    [
        (
            "tests/test_bundle.py",
            "from tensoracle._native import _CacheResult\n",
            "not part of the public interface",
        ),
        (
            "tests/test_native.py",
            "from tensoracle._comparison import np\n",
            "not part of the public interface",
        ),
        (
            "src/tensoracle/bundle.py",
            "from test_bundle import test_inspect_bundle\n",
            "cannot depend on",
        ),
        (
            "tests/native_build.py",
            "from tensoracle._native import _CacheResult\n",
            "not part of the public interface",
        ),
    ],
)
def test_python_verification_access_is_limited_to_its_module(python_sources, path, source, failure):
    """A test cannot inspect another module's internals; production cannot import tests."""
    write_sources(
        python_sources,
        {"tests/test_bundle.py": "def test_inspect_bundle(): pass\n", path: source},
    )
    result = tach_check(python_sources)
    assert result.returncode != 0
    assert failure in result.stdout + result.stderr


@pytest.mark.req("SP-TENSORACLE-082")
def test_python_verification_uses_only_its_owners_private_interface(python_sources):
    """Owning tests can inspect internals while shared helpers use public interfaces."""
    write_sources(
        python_sources,
        {
            "tests/test_bundle.py": (
                "from tensoracle._comparison import np\n"
                "from tensoracle._native import inspect_bundle\n"
            ),
            "tests/test_native.py": (
                "from tensoracle._native import _CacheResult\n"
                "from tensoracle import compare_outputs\n"
            ),
            "tests/native_build.py": "from tensoracle._native import version\n",
        },
    )
    result = tach_check(python_sources)
    assert result.returncode == 0, result.stdout + result.stderr
