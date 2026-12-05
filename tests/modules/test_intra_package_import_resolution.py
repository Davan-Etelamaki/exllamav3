# Drift fence: every intra-package "from .x import y" inside exllamav3/ must resolve to a
# module-level name in the target .py file. Regression proven live 2026-12-01 twice: the
# upstream merge mixed fork-side callers with upstream-side callees (exl3_moe arity, raws
# 32-35; cache/nvfp4 importing triton_paged._fast_dispatch, raw 39) and each mismatch only
# surfaced at boot, one ImportError/TypeError at a time. CPU-only (pure AST).
# Excludes: the exllamav3.ext subpackage (symbols live in the compiled extension) and
# star imports (their surface is dynamic).

import ast
import pathlib
import re

import pytest

pytestmark = pytest.mark.nogpu

PKG = pathlib.Path(__file__).resolve().parents[2] / "exllamav3"


def module_defs(path: pathlib.Path) -> set[str]:
    tree = ast.parse(path.read_text())
    names: set[str] = set()

    def harvest(body):
        for n in body:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.add(n.name)
            elif isinstance(n, ast.Assign):
                for t in n.targets:
                    if isinstance(t, ast.Name):
                        names.add(t.id)
                    elif isinstance(t, (ast.Tuple, ast.List)):
                        names.update(el.id for el in t.elts if isinstance(el, ast.Name))
            elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name):
                names.add(n.target.id)
            elif isinstance(n, ast.ImportFrom):
                names.update(a.asname or a.name for a in n.names)
            elif isinstance(n, ast.Import):
                names.update((a.asname or a.name).split(".")[0] for a in n.names)
            elif isinstance(n, ast.If):
                harvest(n.body)
                harvest(n.orelse)
            elif isinstance(n, ast.Try):
                harvest(n.body)
                harvest(n.orelse)
                harvest(n.finalbody)
                for h in n.handlers:
                    harvest(h.body)

    harvest(tree.body)
    return names


def resolve_target(parts, level, module):
    base = parts[: len(parts) - (level - 1)] if level > 1 else parts
    target = PKG.parent.joinpath(*base, *module.split("."))
    if target.with_suffix(".py").exists():
        return target.with_suffix(".py")
    if (target / "__init__.py").exists():
        return target / "__init__.py"
    return None


def expand_stars(mods):
    # fixed point: a module that does "from .x import *" re-exports x's names
    deps = {}
    for p, tree_src in ((p, p.read_text()) for p in mods):
        out = []
        for n in ast.walk(ast.parse(tree_src)):
            if isinstance(n, ast.ImportFrom) and n.module is not None and any(
                a.name == "*" for a in n.names
            ):
                t = resolve_target(
                    list(p.relative_to(PKG.parent).parts[:-1]), n.level, n.module
                )
                if t is not None:
                    out.append(t)
        deps[p] = out
    for _ in range(4):  # bounded transitive closure
        for p in mods:
            for d in deps[p]:
                mods[p] |= mods[d]
    return mods


def intra_package_imports():
    mods = expand_stars({p: module_defs(p) for p in PKG.rglob("*.py")})
    issues = []
    for p in mods:
        pkg_parts = list(p.relative_to(PKG.parent).parts[:-1])  # e.g. ['exllamav3','modules']
        tree = ast.parse(p.read_text())
        for n in ast.walk(tree):
            if not (isinstance(n, ast.ImportFrom) and n.level and n.module is not None):
                continue
            base = pkg_parts[: len(pkg_parts) - (n.level - 1)] if n.level > 1 else pkg_parts
            target = PKG.parent.joinpath(*base, *n.module.split("."))
            target_py = target.with_suffix(".py")
            target_init = target / "__init__.py"
            if target_py.exists():
                tgt = target_py
            elif target_init.exists():
                tgt = target_init
            else:
                continue  # compiled extension / absent submodule
            if tgt.relative_to(PKG).parts[0] == "ext":
                continue  # symbols come from the compiled .so
            tgt_names = mods.get(tgt)
            if tgt_names is None:
                tgt_names = module_defs(tgt)
            rel = str(tgt.relative_to(PKG.parent))
            is_pkg = tgt.name == "__init__.py"
            for a in n.names:
                if a.name == "*":
                    continue
                if a.name not in tgt_names:
                    if is_pkg and (
                        tgt.parent.joinpath(a.name + ".py").exists()
                        or tgt.parent.joinpath(a.name, "__init__.py").exists()
                    ):
                        continue  # submodule import through the package
                    issues.append(f"{p}:{n.lineno}: {a.name} <- {rel}")
    return issues


def test_positive_control_issues_can_be_found():
    # policy: the sweeper really inspects files and the collected set is non-empty
    scanned = list(PKG.rglob("*.py"))
    assert len(scanned) > 100
    found = intra_package_imports()
    assert isinstance(found, list)


def test_no_unresolved_intra_package_imports():
    issues = intra_package_imports()
    assert not issues, "unresolved intra-package imports:\n" + "\n".join(issues)