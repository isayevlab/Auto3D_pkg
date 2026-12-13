"""Architecture, import-boundary, typing, hygiene, and packaging guardrails for Auto3D 4.0."""

from __future__ import annotations

import ast
import importlib
import json
import math
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src"
PKG_ROOT = SRC_ROOT / "Auto3D"
TESTS_ROOT = REPO_ROOT / "tests"

LAYER_ORDER: dict[str, int] = {
    "foundation": 0,
    "io": 1,
    "domain": 2,
    "engines": 3,
    "orchestration": 4,
    "api": 5,
    "cli": 6,
}

BANNED_L0_IMPORTS: frozenset[str] = frozenset(
    {"rdkit", "torch", "numpy", "pandas", "requests", "psutil", "tqdm", "ase"}
)
BANNED_PACKAGING_DEPS: frozenset[str] = frozenset(
    {"pandas", "requests", "tqdm", "psutil", "send2trash"}
)


def _iter_package_files() -> list[Path]:
    return sorted(PKG_ROOT.rglob("*.py"))


def _module_name_from_path(path: Path) -> str:
    rel = path.relative_to(SRC_ROOT).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _layer_for_module(module_name: str) -> int:
    if module_name == "Auto3D":
        return 6
    parts = module_name.split(".")
    assert parts[0] == "Auto3D" and len(parts) >= 2, f"Unexpected module name: {module_name}"
    top_pkg = parts[1]
    assert top_pkg in LAYER_ORDER, f"Unknown Auto3D layer package {top_pkg!r} in {module_name}"
    return LAYER_ORDER[top_pkg]


def _resolve_relative_module(
    src_module: str, is_pkg_init: bool, level: int, mod: str | None
) -> str:
    parts = src_module.split(".")
    anchor = parts if is_pkg_init else parts[:-1]
    up = level - 1
    if up > len(anchor):
        raise AssertionError(f"Relative import escapes Auto3D in {src_module}: level={level}")
    base = anchor[: len(anchor) - up] if up > 0 else anchor
    if mod:
        return ".".join([*base, *mod.split(".")])
    return ".".join(base)


def _extract_imports(path: Path) -> tuple[set[str], set[str]]:
    """Return ``(top_level_packages, full_auto3d_targets)`` from the entire AST of ``path``."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    src_mod = _module_name_from_path(path)
    is_init = path.name == "__init__.py"
    top_pkgs: set[str] = set()
    auto3d_targets: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top_pkgs.add(alias.name.split(".")[0])
                if alias.name == "Auto3D" or alias.name.startswith("Auto3D."):
                    auto3d_targets.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                resolved = _resolve_relative_module(src_mod, is_init, node.level, node.module)
                top_pkgs.add(resolved.split(".")[0])
                if resolved == "Auto3D" or resolved.startswith("Auto3D."):
                    auto3d_targets.add(resolved)
                    for alias in node.names:
                        if alias.name != "*":
                            auto3d_targets.add(f"{resolved}.{alias.name}")
            elif node.module is not None:
                top_pkgs.add(node.module.split(".")[0])
                if node.module == "Auto3D" or node.module.startswith("Auto3D."):
                    auto3d_targets.add(node.module)
                    for alias in node.names:
                        if alias.name != "*":
                            auto3d_targets.add(f"{node.module}.{alias.name}")

    return top_pkgs, auto3d_targets


def _tarjan_sccs(graph: dict[str, set[str]]) -> list[list[str]]:
    """Return all strongly connected components in ``graph`` using Tarjan's algorithm."""
    index_counter = 0
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    sccs: list[list[str]] = []

    def strongconnect(node: str) -> None:
        nonlocal index_counter
        indices[node] = index_counter
        lowlink[node] = index_counter
        index_counter += 1
        stack.append(node)
        on_stack.add(node)

        for neighbor in sorted(graph.get(node, ())):
            if neighbor not in indices:
                strongconnect(neighbor)
                lowlink[node] = min(lowlink[node], lowlink[neighbor])
            elif neighbor in on_stack:
                lowlink[node] = min(lowlink[node], indices[neighbor])

        if lowlink[node] == indices[node]:
            component: list[str] = []
            while True:
                member = stack.pop()
                on_stack.remove(member)
                component.append(member)
                if member == node:
                    break
            sccs.append(component)

    for vertex in sorted(graph):
        if vertex not in indices:
            strongconnect(vertex)
    return sccs


def _run_cold_python(code: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{SRC_ROOT}{os.pathsep}{existing_pp}" if existing_pp else str(SRC_ROOT)
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
        check=False,
    )


class TestSevenLayerDAG:
    """Enforce the strict 7-layer acyclic DAG across module and function scopes."""

    def test_no_upward_imports_and_valid_layers(self) -> None:
        files = _iter_package_files()
        assert files, "No Python modules found under src/Auto3D"

        all_modules = {_module_name_from_path(path) for path in files}
        upward_violations: list[str] = []

        for path in files:
            src_mod = _module_name_from_path(path)
            src_layer = _layer_for_module(src_mod)
            _, targets = _extract_imports(path)

            for target in sorted(targets):
                resolved = target
                while resolved not in all_modules and "." in resolved:
                    resolved = resolved.rsplit(".", 1)[0]
                if resolved not in all_modules:
                    continue
                dst_layer = _layer_for_module(resolved)
                if dst_layer > src_layer:
                    upward_violations.append(
                        f"{src_mod} (L{src_layer}) -> {resolved} (L{dst_layer})"
                    )

        assert not upward_violations, "Upward layer imports detected:\n" + "\n".join(
            upward_violations
        )

    def test_zero_package_cycles_and_zero_module_cycles(self) -> None:
        files = _iter_package_files()
        all_modules = {_module_name_from_path(path) for path in files}

        module_graph: dict[str, set[str]] = {mod: set() for mod in all_modules}
        package_graph: dict[str, set[str]] = {pkg: set() for pkg in (*LAYER_ORDER, "__root__")}

        for path in files:
            src_mod = _module_name_from_path(path)
            src_pkg = "__root__" if src_mod == "Auto3D" else src_mod.split(".")[1]
            _, targets = _extract_imports(path)

            for target in targets:
                resolved = target
                while resolved not in all_modules and "." in resolved:
                    resolved = resolved.rsplit(".", 1)[0]
                if resolved not in all_modules or resolved == src_mod:
                    continue
                module_graph[src_mod].add(resolved)
                dst_pkg = "__root__" if resolved == "Auto3D" else resolved.split(".")[1]
                if dst_pkg != src_pkg:
                    package_graph[src_pkg].add(dst_pkg)

        pkg_cycles = [comp for comp in _tarjan_sccs(package_graph) if len(comp) > 1]
        assert not pkg_cycles, f"Package-level import cycle(s) detected: {pkg_cycles}"

        mod_cycles = [comp for comp in _tarjan_sccs(module_graph) if len(comp) > 1]
        assert not mod_cycles, f"Module-level SCC cycle(s) detected: {mod_cycles}"

    def test_layer_third_party_boundaries(self) -> None:
        violations: list[str] = []
        l1_banned = {"torch", "numpy", "pandas", "requests", "psutil", "tqdm", "ase"}
        l2_banned = {"torch", "pandas", "requests", "psutil", "tqdm", "ase"}

        for path in _iter_package_files():
            rel = path.relative_to(PKG_ROOT)
            top_pkgs, _ = _extract_imports(path)

            if rel.parts[0] == "io":
                bad = sorted(top_pkgs & l1_banned)
                if bad:
                    violations.append(f"L1 {rel} imports banned packages: {bad}")
            elif rel.parts[0] == "domain":
                bad = sorted(top_pkgs & l2_banned)
                if bad:
                    violations.append(f"L2 {rel} imports banned packages: {bad}")

            if "ase" in top_pkgs and rel.as_posix() != "engines/thermo/ase_bridge.py":
                violations.append(f"ASE imported outside ase_bridge.py: {rel}")

        assert not violations, "\n".join(violations)


class TestLayerIsolationAndColdImportBudget:
    """Enforce pure L0 isolation, process/logging isolation, and cold import budgets."""

    def test_foundation_ast_and_cold_import_isolation(self) -> None:
        foundation_files = sorted((PKG_ROOT / "foundation").rglob("*.py"))
        assert foundation_files

        ast_violations: list[str] = []
        module_names: list[str] = []
        for path in foundation_files:
            top_pkgs, _ = _extract_imports(path)
            bad = sorted(top_pkgs & BANNED_L0_IMPORTS)
            if bad:
                ast_violations.append(f"{path.relative_to(PKG_ROOT)} imports {bad}")
            module_names.append(_module_name_from_path(path))

        assert not ast_violations, "L0 foundation AST violations:\n" + "\n".join(ast_violations)

        script = (
            "import importlib, json, sys\n"
            f"for mod in {module_names!r}:\n"
            "    importlib.import_module(mod)\n"
            f"banned = sorted(m for m in sys.modules if m.split('.')[0] in {sorted(BANNED_L0_IMPORTS)!r})\n"
            "print(json.dumps(banned))\n"
        )
        proc = _run_cold_python(script)
        assert proc.returncode == 0, f"Cold foundation import failed:\n{proc.stderr}"
        loaded_banned = json.loads(proc.stdout)
        assert loaded_banned == [], f"L0 foundation pulled banned modules: {loaded_banned}"

    def test_foundation_process_has_zero_auto3d_imports(self) -> None:
        process_path = PKG_ROOT / "foundation" / "process.py"
        top_pkgs, auto3d_targets = _extract_imports(process_path)
        assert "Auto3D" not in top_pkgs
        assert not auto3d_targets, f"foundation/process.py imports Auto3D: {sorted(auto3d_targets)}"

    def test_logging_runtime_has_zero_heavy_imports(self) -> None:
        logging_runtime_path = PKG_ROOT / "orchestration" / "logging_runtime.py"
        top_pkgs, _ = _extract_imports(logging_runtime_path)
        banned = {"torch", "rdkit", "numpy"}
        assert not (top_pkgs & banned), f"logging_runtime.py imports {sorted(top_pkgs & banned)}"

        script = (
            "import json, sys, Auto3D.orchestration.logging_runtime\n"
            "loaded = sorted(m for m in sys.modules if m.split('.')[0] in {'torch', 'rdkit', 'numpy'})\n"
            "print(json.dumps(loaded))\n"
        )
        proc = _run_cold_python(script)
        assert proc.returncode == 0, f"Cold logging_runtime import failed:\n{proc.stderr}"
        assert json.loads(proc.stdout) == []

    def test_cold_root_import_budget_and_dir_contract(self) -> None:
        script = (
            "import json, sys, Auto3D\n"
            "heavy = sorted(m for m in sys.modules if m.split('.')[0] in {'torch', 'rdkit'})\n"
            "print(json.dumps({\n"
            "    'count': len(sys.modules),\n"
            "    'heavy': heavy,\n"
            "    'dir_matches_all': dir(Auto3D) == sorted(Auto3D.__all__),\n"
            "}))\n"
        )
        proc = _run_cold_python(script)
        assert proc.returncode == 0, f"Cold Auto3D import failed:\n{proc.stderr}"
        payload = json.loads(proc.stdout)
        assert payload["count"] < 250, f"Cold import loaded {payload['count']} modules (>= 250)"
        assert payload["heavy"] == [], (
            f"Cold import Auto3D loaded heavy packages: {payload['heavy']}"
        )
        assert payload["dir_matches_all"] is True

    def test_cold_cli_import_loads_no_torch_or_rdkit(self) -> None:
        script = (
            "import json, sys, Auto3D.cli.app\n"
            "heavy = sorted(m for m in sys.modules if m.split('.')[0] in {'torch', 'rdkit'})\n"
            "print(json.dumps(heavy))\n"
        )
        proc = _run_cold_python(script)
        assert proc.returncode == 0, f"Cold Auto3D.cli.app import failed:\n{proc.stderr}"
        assert json.loads(proc.stdout) == []


class TestPEP561StrictTyping:
    """Verify PEP 561 py.typed exports real signatures and rejects invalid names under mypy --strict."""

    def test_py_typed_marker_and_strict_top_level_typing(self, tmp_path: Path) -> None:
        assert (PKG_ROOT / "py.typed").is_file(), "Missing PEP 561 marker src/Auto3D/py.typed"

        env = os.environ.copy()
        existing_mypypath = env.get("MYPYPATH", "")
        env["MYPYPATH"] = (
            f"{SRC_ROOT}{os.pathsep}{existing_mypypath}" if existing_mypypath else str(SRC_ROOT)
        )

        valid_snippet = tmp_path / "valid_consumer.py"
        valid_snippet.write_text(
            "from Auto3D import Auto3DConfig, compute_thermo, generate_conformers\n"
            "cfg: Auto3DConfig = Auto3DConfig()\n"
            "reveal_type(generate_conformers)\n"
            "reveal_type(Auto3DConfig)\n"
            "reveal_type(compute_thermo)\n",
            encoding="utf-8",
        )
        ok_proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "mypy",
                "--strict",
                "--no-incremental",
                "--cache-dir=/dev/null",
                "--follow-imports=silent",
                "--config-file",
                os.devnull,
                str(valid_snippet),
            ],
            capture_output=True,
            text=True,
            cwd=tmp_path,
            env=env,
            timeout=60,
            check=False,
        )
        assert ok_proc.returncode == 0, (
            f"mypy --strict failed on valid import:\n{ok_proc.stdout}\n{ok_proc.stderr}"
        )
        revealed_lines = [
            line for line in ok_proc.stdout.splitlines() if "Revealed type is" in line
        ]
        assert len(revealed_lines) == 3, f"Unexpected reveal_type output:\n{ok_proc.stdout}"
        for line in revealed_lines:
            assert 'Revealed type is "Any"' not in line, f"Top-level export resolved to Any: {line}"
        assert "ConformerResult" in revealed_lines[0]
        assert "Auto3DConfig" in revealed_lines[1]
        assert "ThermoResult" in revealed_lines[2]

        invalid_snippet = tmp_path / "invalid_consumer.py"
        invalid_snippet.write_text("from Auto3D import does_not_exist\n", encoding="utf-8")
        bad_proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "mypy",
                "--strict",
                "--no-incremental",
                "--cache-dir=/dev/null",
                "--follow-imports=silent",
                "--config-file",
                os.devnull,
                str(invalid_snippet),
            ],
            capture_output=True,
            text=True,
            cwd=tmp_path,
            env=env,
            timeout=60,
            check=False,
        )
        assert bad_proc.returncode != 0, (
            "Expected mypy --strict to reject 'from Auto3D import does_not_exist', "
            f"but it exited 0:\n{bad_proc.stdout}"
        )


class TestSingleSourceLiteralsAndSuiteHygiene:
    """Enforce single-source physical/property constants and clean test patching hygiene."""

    def test_single_source_hartree_and_property_literals(self) -> None:
        hartree_target = 27.211386245988
        property_literals = {"Converged", "E_tot", "G_hartree"}

        hartree_violations: list[str] = []
        prop_violations: list[str] = []

        for path in _iter_package_files():
            rel = path.relative_to(PKG_ROOT).as_posix()
            text = path.read_text(encoding="utf-8")
            tree = ast.parse(text, filename=str(path))

            if rel != "foundation/constants.py" and "27.211386245988" in text:
                hartree_violations.append(rel)

            for node in ast.walk(tree):
                if not isinstance(node, ast.Constant):
                    continue
                if isinstance(node.value, float) and math.isclose(
                    node.value, hartree_target, rel_tol=1e-12, abs_tol=1e-9
                ):
                    if rel != "foundation/constants.py":
                        hartree_violations.append(f"{rel}:{node.lineno}")
                elif isinstance(node.value, str) and node.value in property_literals:
                    if rel != "domain/properties.py":
                        prop_violations.append(f"{rel}:{node.lineno} ({node.value!r})")

        assert not hartree_violations, (
            f"27.211386245988 must appear only in foundation/constants.py: {hartree_violations}"
        )
        assert not prop_violations, (
            "Exact property literals 'Converged'/'E_tot'/'G_hartree' must appear only in "
            f"domain/properties.py: {prop_violations}"
        )

    def test_no_dotted_string_auto3d_patch_calls_in_tests(self) -> None:
        violations: list[str] = []

        for path in sorted(TESTS_ROOT.rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                func = node.func
                is_patch_call = (isinstance(func, ast.Name) and func.id == "patch") or (
                    isinstance(func, ast.Attribute) and func.attr == "patch"
                )
                if not is_patch_call:
                    continue

                target_arg: ast.expr | None = node.args[0] if node.args else None
                if target_arg is None:
                    for kw in node.keywords:
                        if kw.arg == "target":
                            target_arg = kw.value
                            break
                if (
                    isinstance(target_arg, ast.Constant)
                    and isinstance(target_arg.value, str)
                    and target_arg.value.startswith("Auto3D.")
                ):
                    violations.append(
                        f"{path.relative_to(REPO_ROOT)}:{node.lineno} patch({target_arg.value!r})"
                    )

        assert not violations, (
            "Dotted-string patch('Auto3D...') calls are forbidden; use patch.object or "
            "monkeypatch.setattr:\n" + "\n".join(violations)
        )


class TestPackagingMetadata:
    """Validate pyproject.toml, CHANGELOG.md, conda-recipe/meta.yaml, MANIFEST.in, and weights."""

    def test_versions_match_across_pyproject_changelog_and_conda_recipe(self) -> None:
        pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        version = pyproject["project"]["version"]
        assert version == "4.0.0"

        changelog_text = (REPO_ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
        changelog_match = re.search(
            r"^##\s+\[(\d+\.\d+\.\d+)\]", changelog_text, flags=re.MULTILINE
        )
        assert changelog_match is not None, "No SemVer release heading found in CHANGELOG.md"
        assert changelog_match.group(1) == version

        conda_text = (REPO_ROOT / "conda-recipe" / "meta.yaml").read_text(encoding="utf-8")
        conda_match = re.search(r'{%\s*set\s+version\s*=\s*"([^"]+)"\s*%}', conda_text)
        assert conda_match is not None, "No version macro found in conda-recipe/meta.yaml"
        assert conda_match.group(1) == version

    def test_aimnet_python_ceiling_matches_pyproject_marker(self) -> None:
        from Auto3D.engines.potentials.backends.aimnet2 import AIMNET_DEPENDENCY

        assert AIMNET_DEPENDENCY.python_ceiling is not None
        major, minor = AIMNET_DEPENDENCY.python_ceiling
        expected_ceiling = f"{major}.{minor}"

        pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        aimnet_reqs = [
            dep for dep in pyproject["project"]["dependencies"] if dep.lower().startswith("aimnet")
        ]
        assert len(aimnet_reqs) == 1, f"Expected one aimnet dependency, got: {aimnet_reqs}"
        marker_match = re.search(r'python_version\s*<\s*["\'](\d+\.\d+)["\']', aimnet_reqs[0])
        assert marker_match is not None, f"Missing python_version ceiling in {aimnet_reqs[0]!r}"
        assert marker_match.group(1) == expected_ceiling

    def test_zero_removed_legacy_dependencies_in_packaging(self) -> None:
        pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        all_reqs: list[str] = list(pyproject["project"]["dependencies"])
        for extra_deps in pyproject["project"].get("optional-dependencies", {}).values():
            all_reqs.extend(extra_deps)

        pyproject_bad: list[str] = []
        for req in all_reqs:
            pkg_name = re.split(r"[<>=!~;\[\s]", req.strip(), maxsplit=1)[0].lower()
            if pkg_name in BANNED_PACKAGING_DEPS:
                pyproject_bad.append(req)
        assert not pyproject_bad, f"Banned legacy deps in pyproject.toml: {pyproject_bad}"

        conda_text = (REPO_ROOT / "conda-recipe" / "meta.yaml").read_text(encoding="utf-8")
        req_block_match = re.search(
            r"^requirements:\n(.*?)(?=^\S|\Z)", conda_text, flags=re.MULTILINE | re.DOTALL
        )
        assert req_block_match is not None, "Missing requirements section in conda-recipe/meta.yaml"
        conda_bad: list[str] = []
        for line in req_block_match.group(1).splitlines():
            stripped = line.strip()
            if not stripped.startswith("- "):
                continue
            pkg_name = stripped[2:].strip().split()[0].lower()
            if pkg_name in BANNED_PACKAGING_DEPS:
                conda_bad.append(stripped)
        assert not conda_bad, f"Banned legacy deps in conda-recipe/meta.yaml: {conda_bad}"

    def test_manifest_excludes_bytecode_and_pycache(self) -> None:
        manifest_lines = [
            line.strip()
            for line in (REPO_ROOT / "MANIFEST.in").read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        assert any("*.py[cod]" in line and "exclude" in line for line in manifest_lines)
        assert any("__pycache__" in line and "exclude" in line for line in manifest_lines)

    def test_cli_script_entrypoint_and_bundled_ani2xt_weights(self) -> None:
        pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        entry = pyproject["project"]["scripts"]["auto3d"]
        assert entry == "Auto3D.cli.app:app"

        mod_name, attr_name = entry.split(":", 1)
        mod = importlib.import_module(mod_name)
        assert hasattr(mod, attr_name)

        conda_text = (REPO_ROOT / "conda-recipe" / "meta.yaml").read_text(encoding="utf-8")
        assert f"auto3d = {entry}" in conda_text

        weights_path = PKG_ROOT / "engines" / "potentials" / "backends" / "ani2xt_no_repulsion.pt"
        assert weights_path.is_file(), f"Missing bundled ANI2xt weights at {weights_path}"
        assert weights_path.stat().st_size > 0

        pkg_data = pyproject["tool"]["setuptools"]["package-data"]["Auto3D"]
        assert "engines/potentials/backends/*.pt" in pkg_data
        assert "py.typed" in pkg_data


@pytest.mark.parametrize("export_name", ["generate_conformers", "Auto3DConfig", "compute_thermo"])
def test_root_lazy_exports_resolve_at_runtime(export_name: str) -> None:
    import Auto3D

    assert export_name in Auto3D.__all__
    obj = getattr(Auto3D, export_name)
    assert obj is not None
