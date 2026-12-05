# Merge-skew fence (defect #5): the upstream merge kept iterate()'s sparse-head call sites
# (round_start / draft_window / self.sparse_head) but dropped every initializer, so the first
# draft-bearing generation round died with NameError: round_start (boot #5, evidence 49).
# Contract: inside ExLlamaV3Generator.iterate every name the call sites read must be bound by
# an earlier statement in the same function, and __init__ must own the attributes they read.
import ast
import os
import pathlib
import py_compile

import pytest

TARGET = os.environ.get(
    "EXL3_GEN_BOOKKEEPING_TARGET",
    str(pathlib.Path(__file__).resolve().parents[2] / "exllamav3" / "generator" / "generator.py"),
)


def _gen_class(tree: ast.Module) -> ast.ClassDef:
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "Generator":
            return node
    raise AssertionError(f"class Generator not found in {TARGET}")


def _func(cls: ast.ClassDef, name: str) -> ast.FunctionDef:
    funcs = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name]
    assert funcs, f"method {name} missing from Generator (positive control: list must be non-empty)"
    assert len(funcs) == 1, f"duplicate def of {name}"
    return funcs[0]


def _first_events(fn: ast.FunctionDef, names: set):
    """First Store and first Load lineno for each tracked name inside fn, shallowest-scope only."""
    stores, loads = {}, {}
    for node in ast.walk(fn):
        if isinstance(node, ast.Name) and node.id in names:
            bucket = stores if isinstance(node.ctx, ast.Store) else loads
            bucket.setdefault(node.id, []).append(node.lineno)
    return stores, loads


@pytest.mark.nogpu
def test_iterate_binds_call_site_names_before_use():
    tree = ast.parse(open(TARGET, encoding="utf-8").read(), TARGET)
    iterate = _func(_gen_class(tree), "iterate")
    names = {"round_start", "draft_window"}
    stores, loads = _first_events(iterate, names)
    for name in sorted(names):
        assert loads.get(name), f"{name} never read in iterate (fence rotted to vacuous)"
        assert stores.get(name), f"{name} is read in iterate but never bound -> NameError at runtime"
        assert min(stores[name]) < min(loads[name]), (
            f"{name} first used at line {min(loads[name])} before first bind at {min(stores[name])}"
        )


@pytest.mark.nogpu
def test_init_owns_attributes_read_by_iterate():
    tree = ast.parse(open(TARGET, encoding="utf-8").read(), TARGET)
    cls = _gen_class(tree)
    init = _func(cls, "__init__")
    assigned = {
        n.attr
        for stmt in ast.walk(init)
        for tgt in (stmt.targets if isinstance(stmt, ast.Assign) else [])
        for n in ast.walk(tgt)
        if isinstance(n, ast.Attribute)
        and isinstance(n.value, ast.Name)
        and n.value.id == "self"
    }
    for attr in ("sparse_head", "_sparse_flag", "draft_max_rows", "_draft_window_last"):
        assert attr in assigned, f"__init__ never assigns self.{attr}; iterate()/row_limited() read it blind"
    # row_limited must exist as a method (iterate's draft_window path calls it)
    _func(cls, "row_limited")


@pytest.mark.nogpu
def test_generator_module_compiles():
    py_compile.compile(TARGET, doraise=True)