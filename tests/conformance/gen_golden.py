#!/usr/bin/env python3
"""Generate the tests/conformance golden fixtures at the current dev tip.

Requires a torch-capable interpreter and runs CPU-only:

    cd <repo root>
    CUDA_VISIBLE_DEVICES="" python tests/conformance/gen_golden.py

Method:
- exllamav3/cache/nvfp4.py and exllamav3/generator/pagetable.py are parsed with ast and
  their pure functions (nvfp4_quantize, nvfp4_dequantize, _E2M1_BOUNDS,
  _tensor_blake2b_checksum, is_content_hash) are executed from this tip's source, so the
  frozen vectors are that implementation's output, not a paraphrase.
- The gr_mix fold algebra lives inside HyperConnection methods whose fused siblings need
  compiled kernels; the generator transcribes the torch-fallback branches of _mix_identity
  and _mix_unfused and stamps their source-segment sha256 into the manifest, so drift in
  those methods trips regeneration.
- Every vector is cross-checked against the numpy reference in check_conformance.py:
  elementwise paths must be bit-identical; fp32 fold reductions set the manifest
  tolerance from the measured margin with 100x headroom, capped by the checker ceiling.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import platform
import subprocess
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import check_conformance as cc  # noqa: E402

SEED = 20261206
GROUPS = 32
G = GROUPS * cc.GROUP          # 512 elements per row
PAGES, PAGE_TOKENS = 4, 64
B, S, H, D = 2, 3, 4, 32
R = B * S

def _extract(path, names):
    """Exec the named top-level defs/assigns from path in a torch+F+hashlib namespace."""
    src = open(path).read()
    tree = ast.parse(src)
    ns = {"torch": torch, "F": F, "hashlib": hashlib}
    picked, got = [], set()
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            picked.append(node)
            got.add(node.name)
        elif isinstance(node, ast.Assign):
            hit = [t.id for t in node.targets if isinstance(t, ast.Name) and t.id in names]
            if hit:
                picked.append(node)
                got.update(hit)
    missing = sorted(set(names) - got)
    if missing:
        raise RuntimeError(f"ast extraction missing {missing} in {path}")
    exec(compile(ast.Module(body=picked, type_ignores=[]), path, "exec"), ns)
    return ns

def _segment_sha(path, class_name, method_names):
    """sha256 of each Class.method source segment (drift stamp for transcribed algebra)."""
    src = open(path).read()
    tree = ast.parse(src)
    out = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for m in node.body:
                if isinstance(m, ast.FunctionDef) and m.name in method_names:
                    seg = ast.get_source_segment(src, m)
                    out[class_name + "." + m.name] = hashlib.sha256(seg.encode()).hexdigest()
    return out

def build_nvfp4_inputs():
    rng = np.random.default_rng(SEED)
    rows = []
    spread = (10.0 ** rng.uniform(-6.0, 2.0, size=(1, GROUPS, cc.GROUP))).astype(np.float32)
    rows.append((rng.normal(size=(1, GROUPS, cc.GROUP)) * spread).astype(np.float16).reshape(1, G))
    rows.append(np.zeros((1, G), dtype=np.float16))                 # zero-block path
    z = np.zeros((1, G), dtype=np.uint16)
    z[0, 1::2] |= 0x8000                                            # +/-0 pattern
    rows.append(z.view(np.float16))
    lv = np.array(cc.E2M1_LEVELS, dtype=np.float16)
    exact = np.concatenate((-lv[:0:-1], lv))                        # exact level hits
    rows.append(np.resize(exact, (1, G)).astype(np.float16))
    ties = np.zeros((1, G), dtype=np.float16)                       # e4m3 midpoint ties
    gi = 0
    for e in range(-9, 8):
        if gi >= GROUPS:
            break
        if e < -6:
            m = 1 + (e + 9) % 7
            grid = m * 2.0 ** -9
            step = 2.0 ** -9
        else:
            m = (e + 7) % 8
            grid = (8.0 + m) * 2.0 ** (e - 3)
            step = 2.0 ** (e - 3)
        amax6 = 6.0 * (grid + step / 2.0)
        if np.float16(amax6).astype(np.float64) != amax6:
            continue
        blk = ties[0, gi * cc.GROUP:(gi + 1) * cc.GROUP]
        blk[0] = np.float16(amax6)
        blk[1:] = (np.abs(rng.normal(size=cc.GROUP - 1)) * amax6 * 0.4).astype(np.float16)
        gi += 1
    rows.append(ties)
    big = (rng.normal(size=(1, GROUPS, cc.GROUP)) * 900.0).astype(np.float16)
    big[0, :, 0] = np.float16(6000.0)                               # scale clamp-to-448 path
    rows.append(big.reshape(1, G))
    tiny = (rng.normal(size=(1, GROUPS, cc.GROUP)) * 2.0 ** -11).astype(np.float16)
    tiny[0, :, 0] = np.float16(2.0 ** -9)                           # subnormal-e4m3 scale path
    rows.append(tiny.reshape(1, G))
    jitter = (rng.normal(size=(1, G)) * 2.0 ** -14).astype(np.float16)  # all-code-zero path
    rows.append(jitter)
    return np.ascontiguousarray(np.concatenate(rows, axis=0), dtype=np.float16)

def torch_fold_identity(streams, fn, base, scale, rms_eps, hc_eps, post_scale, post_eps):
    """Transcription of HyperConnection._mix_identity torch fallback (fp32)."""
    hc = H
    flat = streams.flatten(2)
    inv = torch.rsqrt(flat.square().mean(dim=-1, keepdim=True) + rms_eps)
    mix = F.linear(flat, fn) * inv
    pre = torch.sigmoid(mix[..., :hc] * scale[0] + base[:hc]) + hc_eps
    post = post_scale * torch.sigmoid(mix[..., hc:] * scale[1] + base[hc:]) + post_eps
    collapsed = torch.matmul(pre.unsqueeze(-2), streams).squeeze(-2)
    return post.reshape(R, H), collapsed.reshape(R, D)

def torch_fold_comb(streams, fn, base, scale, hc_eps, sinkhorn_iters):
    """Transcription of HyperConnection._mix_unfused torch fallback, comb branch."""
    hc = H
    flat = streams.flatten(2)
    mix = F.linear(flat, fn)
    pre_w, post_w, comb_w = mix.split([hc, hc, hc * hc], dim=-1)
    pre_b, post_b, comb_b = base.split([hc, hc, hc * hc])
    pre_s, post_s, comb_s = scale.unbind(0)
    pre = torch.sigmoid(pre_w * pre_s + pre_b) + hc_eps
    post = 2.0 * torch.sigmoid(post_w * post_s + post_b)
    comb = comb_w.view(*comb_w.shape[:-1], hc, hc) * comb_s + comb_b.view(hc, hc)
    comb = torch.softmax(comb, dim=-1) + hc_eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + hc_eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + hc_eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + hc_eps)
    collapsed = (pre.unsqueeze(-1) * streams).sum(dim=2)
    return post.reshape(R, H), comb.reshape(R, hc, hc), collapsed.reshape(R, D)

def margins(gold, mine):
    """Worst absolute error and worst relative error among elements with significant
    magnitude (near-zero goldens are governed by atol, not rel, under allclose)."""
    g = np.asarray(gold, dtype=np.float64)
    m = np.asarray(mine, dtype=np.float64)
    d = np.abs(m - g)
    ad = float(d.max())
    sig = np.abs(g) >= 1e-3
    rd = float((d[sig] / np.abs(g[sig])).max()) if sig.any() else 0.0
    return ad, rd

def main():
    torch.manual_seed(SEED)
    tip = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO).decode().strip()

    nv = _extract(os.path.join(REPO, "exllamav3/cache/nvfp4.py"),
                  ["_E2M1_BOUNDS", "nvfp4_quantize", "nvfp4_dequantize"])
    pt = _extract(os.path.join(REPO, "exllamav3/generator/pagetable.py"),
                  ["_tensor_blake2b_checksum", "is_content_hash"])
    assert tuple(nv["_E2M1_BOUNDS"]) == cc.E2M1_BOUNDS, "E2M1 bounds drifted vs checker"

    arrays = {}

    def put(name, arr, role):
        arr = np.ascontiguousarray(arr)
        fname = name + ".bin"
        arr.tofile(os.path.join(HERE, fname))
        arrays[name] = {"file": fname, "dtype": np.dtype(arr.dtype).str,
                        "shape": list(arr.shape), "role": role}

    # ---- NVFP4 roundtrip ----------------------------------------------------------
    x = build_nvfp4_inputs()
    xt = torch.from_numpy(x)
    packed_t, scale_t = nv["nvfp4_quantize"](xt)
    packed = packed_t.numpy()
    scale = scale_t.view(torch.uint8).numpy()
    dq = nv["nvfp4_dequantize"](packed_t, scale_t).numpy()

    p_n, s_n = cc.nvfp4_quantize(x)
    assert np.array_equal(p_n, packed), "numpy vs torch packed mismatch"
    assert np.array_equal(s_n, scale), "numpy vs torch e4m3 scale bytes mismatch"
    dq_n = cc.nvfp4_dequantize(packed, scale)
    assert np.array_equal(dq_n.view(np.uint16), dq.view(np.uint16)), \
        "numpy vs torch dequant bits mismatch"
    put("nvfp4_x", x, "input")
    put("nvfp4_packed", packed, "golden")
    put("nvfp4_scale", scale, "golden")
    put("nvfp4_dequant", dq, "golden")

    # ---- gr_mix fold algebra -------------------------------------------------------
    fold_sha = _segment_sha(os.path.join(REPO, "exllamav3/modules/hyperconnections.py"),
                            "HyperConnection", {"_mix_identity", "_mix_unfused"})
    assert len(fold_sha) == 2, f"fold source segments not located: {sorted(fold_sha)}"
    rng = np.random.default_rng(SEED + 1)
    streams_np = (rng.normal(size=(B, S, H, D)) * 0.8).astype(np.float32)
    streams_t = torch.from_numpy(streams_np)
    fx = {"rms_eps": 1e-6, "hc_eps": 1e-3, "post_scale": 2.0, "post_eps": 1e-3,
          "sinkhorn_iters": 2}
    id_fn = (rng.normal(size=(2 * H, H * D)) * 0.05).astype(np.float32)
    id_base = (rng.normal(size=(2 * H,)) * 0.5).astype(np.float32)
    id_scale = (1.0 + rng.normal(size=(2,)) * 0.1).astype(np.float32)
    cb_fn = (rng.normal(size=(2 * H + H * H, H * D)) * 0.05).astype(np.float32)
    cb_base = (rng.normal(size=(2 * H + H * H,)) * 0.5).astype(np.float32)
    cb_scale = (1.0 + rng.normal(size=(3,)) * 0.1).astype(np.float32)

    post_i, coll_i = torch_fold_identity(streams_t, torch.from_numpy(id_fn),
                                         torch.from_numpy(id_base), torch.from_numpy(id_scale),
                                         fx["rms_eps"], fx["hc_eps"], fx["post_scale"],
                                         fx["post_eps"])
    post_c, comb_c, coll_c = torch_fold_comb(streams_t, torch.from_numpy(cb_fn),
                                             torch.from_numpy(cb_base), torch.from_numpy(cb_scale),
                                             fx["hc_eps"], fx["sinkhorn_iters"])

    st2 = streams_np.reshape(R, H, D)
    pi0, pi1 = cc.fold_identity(st2, id_fn, id_base, id_scale, fx["rms_eps"], fx["hc_eps"],
                                fx["post_scale"], fx["post_eps"])
    pc0, pc1, pc2 = cc.fold_comb(st2, cb_fn, cb_base, cb_scale, fx["hc_eps"], fx["sinkhorn_iters"])
    pairs = [(post_i, pi0), (coll_i, pi1), (post_c, pc0), (comb_c, pc1), (coll_c, pc2)]
    max_ad = max_rd = 0.0
    for gold, mine in pairs:
        ad, rd = margins(gold, mine)
        max_ad, max_rd = max(max_ad, ad), max(max_rd, rd)
    rtol = max(1e-6, min(1e-4, 10.0 * max_rd))
    atol = max(1e-8, min(1e-5, 10.0 * max_ad))
    for name, (gold, mine) in zip(("id_post", "id_collapsed", "comb_post", "comb_comb",
                                   "comb_collapsed"), pairs):
        if not np.allclose(gold, mine, rtol=rtol, atol=atol):
            raise RuntimeError(f"fold reference diverged on {name}: rel={max_rd:.3e} "
                               f"abs={max_ad:.3e} at rtol={rtol:.1e} atol={atol:.1e}")
    print(f"fold margins: rel_max={max_rd:.3e} abs_max={max_ad:.3e} "
          f"-> rtol={rtol:.1e} atol={atol:.1e}")

    put("grmix_streams", streams_np, "input")
    put("grmix_id_fn", id_fn, "input")
    put("grmix_id_base", id_base, "input")
    put("grmix_id_scale", id_scale, "input")
    put("grmix_comb_fn", cb_fn, "input")
    put("grmix_comb_base", cb_base, "input")
    put("grmix_comb_scale", cb_scale, "input")
    put("grmix_id_post", post_i, "golden")
    put("grmix_id_collapsed", coll_i, "golden")
    put("grmix_comb_post", post_c, "golden")
    put("grmix_comb_comb", comb_c, "golden")
    put("grmix_comb_collapsed", coll_c, "golden")

    # ---- page-hash chain -----------------------------------------------------------
    pages = np.zeros((PAGES, PAGE_TOKENS), dtype=np.int32)
    pages[0] = rng.integers(1, 150000, size=PAGE_TOKENS).astype(np.int32)
    pages[1] = rng.integers(1, 150000, size=PAGE_TOKENS).astype(np.int32)
    pages[2] = pages[0]        # repeated content, deeper chain position
    pages[3] = pages[1]
    ts = torch.from_numpy(pages)
    chain_t, prev = [], None
    for i in range(PAGES):
        prev = pt["_tensor_blake2b_checksum"](ts[i], prev)
        assert pt["is_content_hash"](prev)
        chain_t.append(prev)
    chain_n, prev = [], None
    for i in range(PAGES):
        prev = cc.page_hash(pages[i], prev)
        chain_n.append(prev)
    assert chain_t == chain_n, "numpy vs torch page-hash chain mismatch"
    put("pagehash_tokens", pages, "input")
    counter = np.frombuffer((1).to_bytes(16, "big"), dtype=np.uint8)
    put("pagehash_counter_sample", counter, "input")
    assert not pt["is_content_hash"](counter.tobytes())
    assert not cc.is_content_hash(counter.tobytes())

    manifest = {
        "lattice": {"e2m1_bounds": list(cc.E2M1_BOUNDS),
                    "e2m1_levels": list(cc.E2M1_LEVELS),
                    "e4m3": {"mant_bits": cc.E4M3_MANT_BITS, "bias": cc.E4M3_BIAS,
                             "emin_normal": cc.E4M3_EMIN_NORMAL, "max": cc.E4M3_MAX},
                    "group": cc.GROUP, "hash_digest_size": cc.HASH_DIGEST_SIZE},
        "tolerances": {"rtol": rtol, "atol": atol},
        "fold_params": fx,
        "arrays": arrays,
        "lists": {"pagehash_chain": [h.hex() for h in chain_t]},
        "origin": {"tip_sha": tip,
                   "generated_by": "tests/conformance/gen_golden.py",
                   "sources": ["exllamav3/cache/nvfp4.py",
                               "exllamav3/generator/pagetable.py",
                               "exllamav3/modules/hyperconnections.py"],
                   "fold_source_sha": fold_sha,
                   "torch": torch.__version__, "numpy": np.__version__,
                   "python": platform.python_version()},
    }
    with open(os.path.join(HERE, "conformance_manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=1, sort_keys=True)
        fh.write("\n")
    print(f"FIXTURES WRITTEN: tip {tip[:12]} arrays={len(arrays)} seed={SEED}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
