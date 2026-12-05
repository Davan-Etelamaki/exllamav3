"""
Merge-skew fence (crash #4): the config bound to the official arch string
"Inkling2LoopForConditionalGeneration" (upstream Inkling2LoopConfig after the
full-upstream merge) must mount the component pack's head/ subdirectory into
config.stc, exactly as the fork's text config always did. Without it,
model.llm.unembed.* — which lives ONLY in head/ for packs whose PACK_FORMAT
declares requires_explicit_separate_head — is invisible and Linear.load()
raises "No tensors found for model.llm.unembed".

Two arms:
1. AST: Inkling2LoopConfig.__init__ contains an os.path.isdir("<dir>/head")-guarded
   stc.add_tensor_files(head_dir) call. Positive control: the class must be found
   (non-empty extraction) before the mount assertion.
2. Functional: a synthetic pack dir (root shard + head/ shard) shows the head
   keys ABSENT before add_tensor_files(head) and PRESENT after — proving the
   mount mechanism is what bridges the gap.

Runs CPU-only (pytest.mark.nogpu).
"""
import ast
import json
import os
import struct
import sys

import pytest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TARGET_DEFAULT = os.path.join(REPO_ROOT, "exllamav3", "architecture", "inkling2_loop.py")


def _class_init_body(path: str, class_name: str) -> ast.FunctionDef:
    with open(path, encoding="utf8") as f:
        tree = ast.parse(f.read(), filename=path)
    cls = next((n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name), None)
    assert cls is not None, f"class {class_name} not found in {path} (positive control)"
    init = next((n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"), None)
    assert init is not None, f"{class_name}.__init__ not found (positive control)"
    return init


def _mounts_head(init: ast.FunctionDef) -> bool:
    calls = [
        n for n in ast.walk(init)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "add_tensor_files"
    ]
    assert calls, "no add_tensor_files(...) call in __init__ (positive control: extraction non-empty)"
    isdir = [
        n for n in ast.walk(init)
        if isinstance(n, ast.Call)
        and (
            (isinstance(n.func, ast.Attribute) and n.func.attr == "isdir")
            or (isinstance(n.func, ast.Name) and n.func.id == "isdir")
        )
    ]
    assert isdir, "no isdir() guard in __init__ (flat packs must stay untouched)"
    join_dirs = [
        n for n in ast.walk(init)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "join"
        and any(isinstance(a, ast.Constant) and a.value == "head" for a in n.args)
    ]
    assert join_dirs, 'no os.path.join(..., "head") in __init__'
    for call in calls:
        arg = call.args[0] if call.args else None
        if isinstance(arg, ast.Name):
            assigned = [
                n for n in ast.walk(init)
                if isinstance(n, ast.Assign)
                and isinstance(n.value, ast.Call)
                and any(isinstance(a, ast.Constant) and a.value == "head" for a in n.value.args)
                and any(isinstance(t, ast.Name) and t.id == arg.id for t in n.targets)
            ]
            if assigned:
                return True
    return False


@pytest.mark.nogpu
def test_official_config_mounts_head_dir():
    path = os.environ.get("EXL3_HEAD_MOUNT_TARGET", TARGET_DEFAULT)
    init = _class_init_body(path, "Inkling2LoopConfig")
    assert _mounts_head(init), (
        "Inkling2LoopConfig (arch string Inkling2LoopForConditionalGeneration) lost the "
        "head/ component-pack mount; model.llm.unembed will not load"
    )


def _write_safetensors(path: str, keys):
    header = {k: {"dtype": "F32", "shape": [1], "data_offsets": [4 * i, 4 * (i + 1)]}
              for i, k in enumerate(keys)}
    hb = json.dumps(header).encode("utf8")
    pad = (-len(hb)) % 8
    hb += b" " * pad
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        f.write(b"\x00" * (4 * len(keys)))


@pytest.mark.nogpu
def test_add_tensor_files_bridges_head(tmp_path):
    from exllamav3.loader.safetensors import SafetensorsCollection
    pack = tmp_path / "pack"
    (pack / "head").mkdir(parents=True)
    _write_safetensors(str(pack / "model-00001.safetensors"), ["model.llm.embed.weight"])
    _write_safetensors(
        str(pack / "head" / "head.safetensors"),
        ["model.llm.unembed.trellis", "model.llm.unembed.svh",
         "model.llm.unembed.suh", "model.llm.unembed.mul1"],
    )
    stc = SafetensorsCollection(str(pack))
    key = "model.llm.unembed.trellis"
    assert not stc.has_tensor(key), "control broken: head key visible without mount"
    stc.add_tensor_files(str(pack / "head"))
    assert stc.has_tensor(key), "add_tensor_files(head) failed to bridge unembed keys"
    assert stc.has_tensor_group("model.llm.unembed", [["sv", "svh"], ["su", "suh"], "trellis"]), \
        "unembed tensor group not resolvable after mount"