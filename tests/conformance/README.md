# tests/conformance — golden vectors for the quant lattice, fold algebra and page hash

Frozen binary fixtures pinning the exact behavior of three pure-data subsystems, so a
future engine implementation (the V rewrite) can be conformed bit-for-bit without a GPU:

| family | source under test | fixture | match rule |
|---|---|---|---|
| NVFP4 roundtrip | `exllamav3/cache/nvfp4.py` (`nvfp4_quantize` / `nvfp4_dequantize`) | `nvfp4_x.bin` → `nvfp4_packed.bin` + `nvfp4_scale.bin` (E4M3 bytes) + `nvfp4_dequant.bin` | bit-exact |
| gr_mix fold | `HyperConnection._mix_identity` / `_mix_unfused` torch fallback branches | `grmix_*.bin` (post / comb / collapsed) | `rtol`/`atol` from `conformance_manifest.json`, measured margin x10 |
| page hash chain | `exllamav3/generator/pagetable.py` (`_tensor_blake2b_checksum` / `is_content_hash`) | `pagehash_tokens.bin` → `pagehash_chain` digests in the manifest | bit-exact |

## Run

    python3 tests/conformance/check_conformance.py     # numpy + stdlib only, ~10 ms

Exit 0 = PASS. Any input-byte or golden-byte change in a fixture flips the recomputation
against the golden output and exits 1 (verified by flipping one byte in a packed fixture
and one token in the page fixture: three FAIL lines, exit 1).

## Regenerating

    cd <repo root>
    CUDA_VISIBLE_DEVICES="" python tests/conformance/gen_golden.py

The generator ast-extracts the nvfp4 and pagetable functions from this tip's source and
executes them (torch CPU), transcribes the two HyperConnection fold fallback formulas,
and refuses to write unless its numpy reference reproduces the elementwise paths
bit-for-bit; fold tolerance comes from the measured fp32 margin. Drift stamps
(`origin.fold_source_sha`, `origin.tip_sha`) record which sources produced the fixtures.

## Scope notes

- Inputs cover special-value bands: zeros and signed zeros, exact E2M1 level hits,
  E4M3 scale midpoint ties, clamp-to-448 rows, subnormal-scale rows, near-zero rows,
  plus seeded magnitude-spread rows.
- Fixture page size is 64 tokens (lightness); production `PAGE_SIZE` is 256 — the hash
  is a byte stream, page extent does not enter the algorithm.
- The fold vectors freeze the torch-fallback algebra; the fused Triton/CUDA siblings
  are not exercised here (CPU-only lane). The manifest stamps their source segments so
  any edit to those methods trips regeneration review.
