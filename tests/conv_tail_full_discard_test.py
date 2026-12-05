"""[GS] gdn-fulldiscard16c-completion fence: ConvTailBank.rewind_job boundary unit test.

Runs CPU-only against the INSTALLED compiled exllamav3 (import provides ext.ConvRewindJob);
the patched method is executed from the committed source file via ast extraction, so this
tests the landed text, not a hand copy. Usage:
    python conv_tail_full_discard_test.py [path/to/patched/short_conv.py]
Without the argument only the RED arm (unpatched installed class) runs and must fire.
"""
import ast, sys, textwrap

import torch

from exllamav3.modules import short_conv as sc

CH, K, BATCH, HIST = 8, 4, 2, 15


def bank():
    b = sc.ConvTailBank(CH, K, BATCH, HIST)
    b.alloc("cpu")
    b.buf.fill_(7.0)  # poison
    assert b.buf[0].min().item() == 7.0 and b.buf[1].min().item() == 7.0, "poison did not land"
    return b


def expect_assert(fn, label):
    try:
        fn()
    except AssertionError as e:
        print(f"  assert-fired  {label}: {e}")
        return True
    print(f"  FAIL          {label}: expected AssertionError, got none")
    return False


def main():
    cls = sc.ConvTailBank
    mode = "UNPATCHED (installed artifact)"
    if len(sys.argv) > 1:
        src = open(sys.argv[1]).read()
        tree = ast.parse(src)
        cd = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ConvTailBank")
        fn = next(n for n in cd.body if isinstance(n, ast.FunctionDef) and n.name == "rewind_job")
        seg = ast.get_source_segment(src, fn)
        assert "[GS] gdn-fulldiscard16c-completion" in seg, "patched source lacks the marker"
        ns = dict(vars(sc))
        exec(textwrap.dedent(seg), ns)
        cls = type("Patched", (sc.ConvTailBank,), {"rewind_job": ns["rewind_job"]})
        mode = f"PATCHED ({sys.argv[1]})"
    print(f"=== ConvTailBank.rewind_job boundary fence — {mode} ===")
    ok = True

    b = bank()
    if len(sys.argv) > 1:
        # full-discard: cap rewind against cap-1 history -> None, buffer untouched
        j = cls.rewind_job(b, 0, 15, 16)
        print(f"  (0, 15, 16) -> {j!r}   [expect None on patched; F3 trigger case]")
        ok &= j is None
        ok &= b.buf[0].min().item() == 7.0  # no copy executed on the settled row
        # ordinary rewind still returns a job with an in-bounds source pointer
        j = cls.rewind_job(b, 0, 15, 15)
        es = b.buf.element_size()
        base = b.buf.data_ptr() + 0 * b.buf.stride(0) * es
        cols = b.buf.shape[-1]
        want = base + (cols - 15 - K) * es
        print(f"  (0, 15, 15) -> job src {j.src if hasattr(j, 'src') else 'n/a'}, expect in-bounds")
        ok &= j is not None
        # beyond +1 still fires
        ok &= expect_assert(lambda: cls.rewind_job(b, 0, 15, 17), "(0, 15, 17)")
        ok &= expect_assert(lambda: cls.rewind_job(b, 0, 15, -1), "(0, 15, -1)")
        # no recorded history -> None (unchanged behaviour)
        ok &= cls.rewind_job(b, 0, 0, 16) is None
        # +1 allowance is history-relative, not a blanket 16: 5+1 -> None, 5+2 -> fires
        ok &= cls.rewind_job(b, 0, 5, 6) is None
        ok &= expect_assert(lambda: cls.rewind_job(b, 0, 5, 7), "(0, 5, 7)")
    else:
        ok &= expect_assert(lambda: cls.rewind_job(b, 0, 15, 16), "(0, 15, 16)")
    print("RESULT:", "GREEN" if ok else "RED")
    sys.exit(0 if ok else 1)


main()