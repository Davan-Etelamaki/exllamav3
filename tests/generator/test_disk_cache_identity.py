"""CPU fence for the disk-tier engine identity: content-hash identity is stable
across calls (mtime-independent), and enforce_engine_identity rotates only on a
real identity change, stamping the new dir."""
import os
from exllamav3.generator import disk_cache as dc


def test_identity_stable_across_calls():
    a = dc.engine_build_identity()
    b = dc.engine_build_identity()
    assert a == b and len(a) == 16


def test_enforce_rotation(tmp_path):
    d = str(tmp_path / "tier")
    # fresh: created + stamped, no rotation
    assert dc.enforce_engine_identity(d, "aaaa") is False
    assert open(os.path.join(d, ".engine_id")).read().strip() == "aaaa"
    # same identity: no rotation
    assert dc.enforce_engine_identity(d, "aaaa") is False
    # different identity: rotate, restamp
    assert dc.enforce_engine_identity(d, "bbbb") is True
    assert open(os.path.join(d, ".engine_id")).read().strip() == "bbbb"
