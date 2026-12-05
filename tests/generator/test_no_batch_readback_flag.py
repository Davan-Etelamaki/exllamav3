"""
CPU regression for the _NO_BATCH_READBACK module flag.

Incident 2026-12-01: the upstream-merge resolution (b7a355c7, hunk @@ -26,23 +55,12 @@
of exllamav3/generator/generator.py) kept "ours" for the module-header region and dropped
the upstream definition line `_NO_BATCH_READBACK = False` (added by 288d0434 as an env-derived
switch, converted to the plain module default by afd64978), while the batchable read-site
inside Generator.iterate_gen survived. Every generation aborted with
NameError: name '_NO_BATCH_READBACK' is not defined.

Tests:
(a) importing exllamav3.generator.generator defines the symbol with upstream's default False;
(b) the REAL batchable predicate expression extracted from iterate_gen selects the batched
    readback when the flag is False and the serial path when it is True, all other operands
    held batchable. Wiring is proven against the shipped source, not a reimplementation.
"""

import ast
import pathlib
from types import SimpleNamespace

import pytest

import exllamav3.generator.generator as gen_mod

# Wiring tests need no CUDA device: they assert on the module symbol and evaluate the shipped
# source expression. Without nogpu the repo conftest skips every test on GPU-less machines,
# which would mask a missing definition (exactly the incident this test guards).
pytestmark = pytest.mark.nogpu

GEN_SRC = pathlib.Path(__file__).resolve().parents[2] / "exllamav3" / "generator" / "generator.py"


def _batchable_assigns():
    """All `batchable = ...` assignments in Generator.iterate_gen whose value reads the flag."""
    tree = ast.parse(GEN_SRC.read_text(encoding = "utf-8"))
    out = []
    for fn in ast.walk(tree):
        if not (isinstance(fn, ast.FunctionDef) and fn.name == "iterate_gen"):
            continue
        for node in ast.walk(fn):
            if not isinstance(node, ast.Assign):
                continue
            if not any(isinstance(t, ast.Name) and t.id == "batchable" for t in node.targets):
                continue
            reads_flag = any(
                isinstance(sub, ast.Name) and sub.id == "_NO_BATCH_READBACK"
                for sub in ast.walk(node.value)
            )
            if reads_flag:
                out.append(node)
    return out


def test_import_defines_symbol():
    # (a) positive control for the NameError: the name must exist at import time
    assert hasattr(gen_mod, "_NO_BATCH_READBACK"), \
        "module flag _NO_BATCH_READBACK missing from exllamav3.generator.generator"
    assert gen_mod._NO_BATCH_READBACK is False, \
        "upstream default (afd64978) is False; found {!r}".format(gen_mod._NO_BATCH_READBACK)


def test_source_carries_upstream_definition():
    # pin the defining statement itself, so a future merge cannot keep only the read-site
    tree = ast.parse(GEN_SRC.read_text(encoding = "utf-8"))
    defs = [
        stmt for stmt in tree.body
        if isinstance(stmt, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "_NO_BATCH_READBACK" for t in stmt.targets)
    ]
    assert len(defs) == 1, "expected exactly one module-level definition, found {}".format(len(defs))
    assert isinstance(defs[0].value, ast.Constant) and defs[0].value.value is False


def test_iterate_gen_predicate_selects_per_flag():
    # (b) evaluate the shipped expression, not a copy of it
    assigns = _batchable_assigns()
    assert assigns, "no batchable assignment reading _NO_BATCH_READBACK in iterate_gen"  # policy: non-empty extraction
    code = ast.Expression(body = assigns[0].value)
    ast.fix_missing_locations(code)
    expr = compile(code, str(GEN_SRC), "eval")
    for flag, expect in ((False, True), (True, False)):
        job = SimpleNamespace(
            checkpoint = None,
            forced_ids = None,
            new_tokens = 8,
            min_new_tokens = 0,
            filters = [],
            sampler = SimpleNamespace(reqs_past_ids = False),
        )
        env = {
            "_NO_BATCH_READBACK": flag,
            "a": 0,
            "b": 1,
            "job": job,
            "any": any,
        }
        got = eval(expr, env)
        assert got is expect, \
            "flag {} must {} the batched path, predicate gave {!r}".format(
                flag, "select" if expect else "force serial for", got)