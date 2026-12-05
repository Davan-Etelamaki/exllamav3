# Contract fence: every ext.exl3_moe(...) call site in block_sparse_mlp.py must
# match the C++ declaration in exllamav3_ext/quant/exl3_moe.cuh exactly.
# Regression proven live 2026-12-01: the upstream merge brought the 40-parameter
# kernel (Ks_* per-expert bitrate triple + bool codebook flags) while the python
# fused-mode callers still passed 37 args -> TypeError at boot on lane.
# RED on unpatched source (37 != 40); GREEN on patched. CPU-only (pure AST/text).

import ast
import pathlib
import re

import pytest

pytestmark = pytest.mark.nogpu

ROOT = pathlib.Path(__file__).resolve().parents[2]
PY = ROOT / "exllamav3" / "modules" / "block_sparse_mlp.py"
CUH = ROOT / "exllamav3" / "exllamav3_ext" / "quant" / "exl3_moe.cuh"


def decl_param_count() -> int:
    # strip line comments first: "(num_active,)" inside a trailing comment
    # otherwise counts as a top-level parameter separator
    text = "".join(
        re.sub(r"//.*", "", line) + "\n" for line in CUH.read_text().splitlines()
    )
    m = re.search(r"\bvoid\s+exl3_moe\s*\(", text)
    assert m is not None, "exl3_moe declaration not found in " + str(CUH)
    depth = 1
    i = m.end()
    commas = 0
    while depth:
        ch = text[i]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif ch == "," and depth == 1:
            commas += 1
        i += 1
    # count parameters: commas at top level + 1 (declaration always has >= 1 param)
    return commas + 1


def call_sites():
    tree = ast.parse(PY.read_text())
    sites = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "exl3_moe"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "ext"
        ):
            sites.append(node)
    return sites


def test_there_are_exl3_moe_call_sites():
    # positive control: a zero-emitting fence must be shown non-empty
    assert len(call_sites()) >= 2, "expected at least 2 ext.exl3_moe call sites"


def test_every_call_matches_declaration_arity():
    n = decl_param_count()
    for site in call_sites():
        assert not site.keywords, f"call at line {site.lineno}: keywords not allowed"
        assert len(site.args) == n, (
            f"call at line {site.lineno} passes {len(site.args)} args but "
            f"exl3_moe.cuh declares {n}"
        )


def test_optional_bitrate_triple_is_explicitly_none():
    # positions: 9 = act_function, 10-12 = K_gate/K_up/K_down, 13-15 = Ks_*
    # the fused-mode pack is uniform-bitrate: the Ks triple must be present
    # and None (adding a per-expert table later means passing real int32 tensors)
    for site in call_sites():
        for pos in (13, 14, 15):
            arg = site.args[pos]
            assert isinstance(arg, ast.Constant) and arg.value is None, (
                f"call at line {site.lineno}: arg {pos} must be None (Ks_* "
                f"per-expert bitrate tables), got {ast.unparse(arg)}"
            )


def test_codebook_flags_position_stay_mcg_mul1_attrs():
    # positions 25-30: six bool flags derived from *_mcg/*_mul1 projections
    expected_suffixes = ["mcg", "mul1", "mcg", "mul1", "mcg", "mul1"]
    for site in call_sites():
        for pos, suffix in zip(range(25, 31), expected_suffixes):
            arg = site.args[pos]
            assert isinstance(arg, ast.Attribute) and arg.attr == suffix, (
                f"call at line {site.lineno}: arg {pos} expected .{suffix}, "
                f"got {ast.unparse(arg)}"
            )