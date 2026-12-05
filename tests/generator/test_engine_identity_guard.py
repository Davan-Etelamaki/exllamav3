# Fence for the disk-tier engine-identity stamp (2026-12-02 cross-wheel
# poisoning incident: KeyError (6,0) restoring recurrent state written by a different engine
# build under the same cache key). Every zero-emitting check names its positive control.
import os

from exllamav3.generator.disk_cache import engine_build_identity, enforce_engine_identity

import pytest

pytestmark = pytest.mark.nogpu


def test_identity_deterministic_and_build_sensitive(monkeypatch):
    a = engine_build_identity()
    b = engine_build_identity()
    assert a == b and len(a) == 16  # positive control: stable, non-empty
    real = os.path.getmtime
    monkeypatch.setattr(os.path, "getmtime", lambda p: real(p) + (10**9 if str(p).endswith("job.py") else 0))
    c = engine_build_identity()
    monkeypatch.undo()
    assert c != a  # touching any counted module must change the identity (rotation trigger)


def test_fresh_dir_gets_stamp_without_rotation(tmp_path):
    ident = engine_build_identity()
    d = tmp_path / "abcd1234"
    assert enforce_engine_identity(str(d), ident) is False
    assert (d / ".engine_id").read_text().strip() == ident


def test_same_identity_keeps_warm_pages(tmp_path):
    ident = engine_build_identity()
    d = tmp_path / "k"
    enforce_engine_identity(str(d), ident)
    pages = d / "pages"
    pages.mkdir()
    warm = pages / "a.kv"
    warm.write_bytes(b"x" * 8)
    assert enforce_engine_identity(str(d), ident) is False
    assert warm.exists()  # positive control: a same-build cache survives untouched


def test_foreign_identity_rotates_rather_than_poisons(tmp_path):
    ident = engine_build_identity()
    d = tmp_path / "k"
    d.mkdir()
    (d / ".engine_id").write_text("0123456789abcdef")  # a different wheel wrote this
    pages = d / "pages"
    pages.mkdir()
    poison = pages / "a.rs"
    poison.write_bytes(b"poison")
    assert enforce_engine_identity(str(d), ident) is True
    assert not poison.exists()  # foreign state is gone, never restored → no KeyError path
    assert (d / ".engine_id").read_text().strip() == ident
    assert not list(tmp_path.glob("k.stale-*"))  # rotated-out tree is deleted, not reused


def test_unstamped_pre_guard_dir_rotates(tmp_path):
    ident = engine_build_identity()
    d = tmp_path / "k"
    (d / "pages").mkdir(parents=True)
    (d / "pages" / "x.kv").write_bytes(b"p")  # unattributed state from before the guard
    assert enforce_engine_identity(str(d), ident) is True
    assert not (d / "pages" / "x.kv").exists()
    assert (d / ".engine_id").read_text().strip() == ident