"""
CPU fence for the 2026-12-02 union-merge drop audit.

Merge b7a355c776a8 kept "ours"/upstream READ SITES for several local variables while
dropping their DEFINITION lines (same class as _NO_BATCH_READBACK and draft_cpu, which
shipped first). Each victim below was proven UNBOUND on the merge tip by a dis/AST scan
(raw: evidence/2026-12-02-drop-audit/undefined_names_scan.txt + bytecode dumps) and is
restored in generator.py. This fence pins the definitions: if a future merge drops one
again, this test REDs before a wheel does.

Positive control: the names are asserted PRESENT as function-local bindings;
the same scan against the pre-fix tip produced UNBOUND for every row below (raw saved).
"""
import ast
import pathlib

import pytest

pytestmark = pytest.mark.nogpu

SRC = pathlib.Path(__file__).resolve().parents[2] / "exllamav3" / "generator" / "generator.py"

REQUIRED_LOCAL = {
    "iterate_draftmodel_mtp_gen": ["ready", "_async_conf"],   # restored 2026-12-02 drop-audit
    "iterate_gen": ["seq_kvp", "draft_cpu"],                  # seq_kvp restored; draft_cpu fixed 4296fdb
}

def _local_names(fn: ast.AST) -> set:
    names = set(a.arg for a in fn.args.args + fn.args.posonlyargs + fn.args.kwonlyargs)
    if fn.args.vararg:
        names.add(fn.args.vararg.arg)
    if fn.args.kwarg:
        names.add(fn.args.kwarg.arg)
    for n in ast.walk(fn):
        if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
            names.add(n.id)
        elif isinstance(n, (ast.Global, ast.Nonlocal)):
            names.update(n.names)
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(n.name)
    return names

@pytest.fixture(scope="module")
def funcs():
    tree = ast.parse(SRC.read_text())
    return {n.name: n for n in ast.walk(tree)
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}

def test_positive_control_extraction_is_nonempty(funcs):
    # policy: the extraction must find the functions at all, else every pin below is vacuous
    missing = [f for f in REQUIRED_LOCAL if f not in funcs]
    assert not missing, f"functions vanished from generator.py: {missing}"

@pytest.mark.parametrize("fn_name,var_names", sorted(REQUIRED_LOCAL.items()))
def test_dropped_definitions_are_restored(funcs, fn_name, var_names):
    bound = _local_names(funcs[fn_name])
    for var in var_names:
        assert var in bound, (
            f"{fn_name}: '{var}' is not a local binding — a merge dropped its definition "
            "again (NameError/UnboundLocalError at runtime; see 2026-12-02 drop audit)")
