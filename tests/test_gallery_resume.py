"""Gallery timings must belong to one checkout, driver and set of notebooks."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "bench/gallery")]

import harness  # noqa: E402
import intercept  # noqa: E402
import timing  # noqa: E402


@pytest.fixture
def gallery(tmp_path, monkeypatch):
    code = tmp_path / "bench/gallery/timing.py"
    code.parent.mkdir(parents=True)
    code.write_text("seed = 100")
    binary = tmp_path / "mojo-nuts"
    binary.write_bytes(b"driver")
    path = tmp_path / "example.ipynb"
    path.write_text("example")
    monkeypatch.setenv("PYTENSOR_MOJO_SAMPLER", str(binary))
    monkeypatch.setattr(intercept, "ROOT", tmp_path)
    monkeypatch.setattr(harness, "available", lambda: True)
    monkeypatch.setattr(harness, "path_of", lambda nb: path)
    monkeypatch.setattr(harness, "resolve", lambda name: SimpleNamespace(id=name))

    def child(nb, scratch, *args, **kwargs):
        env = intercept.fingerprint()
        rows = [{"type": "env", "env": env, "env_id": env["id"]},
                {"type": "notebook", "notebook": nb.id, "status": "ok"}]
        scratch.write_text("".join(json.dumps(row) + "\n" for row in rows))

    monkeypatch.setattr(harness, "run_child", child)
    return SimpleNamespace(out=tmp_path / "timing.jsonl", table_only=False, reps=2, budget=30,
                           notebooks="example", offline=False, as_written_only=True)


@pytest.mark.parametrize("file", ["bench/gallery/timing.py", "bench/gallery/pmf_block.mojo", "mojo-nuts", "example.ipynb"])
def test_resume_after_local_edit(gallery, tmp_path, monkeypatch, file):
    timing.run(gallery)
    data = gallery.out.read_bytes()
    monkeypatch.setattr(harness, "run_child", lambda *a, **kw: pytest.fail("repeated completed notebook"))
    timing.run(gallery)
    (tmp_path / file).write_text("seed = 1500")
    with pytest.raises(ValueError, match="source"):
        timing.run(gallery)
    assert gallery.out.read_bytes() == data
    gallery.table_only = True
    timing.run(gallery)


@pytest.mark.parametrize("change", ["code", "kernel", "notebook"])
def test_reject_changed_child_before_commit(gallery, tmp_path, monkeypatch, change):
    timing.run(gallery)
    data = gallery.out.read_bytes()
    gallery.notebooks = "second"
    child = harness.run_child

    def changed(nb, scratch, *args, **kwargs):
        child(nb, scratch, *args, **kwargs)
        if change == "kernel":
            scratch.write_text(scratch.read_text().replace(intercept.fingerprint()["id"], "other"))
        else:
            (tmp_path / ("bench/gallery/timing.py" if change == "code" else "example.ipynb")).write_text("changed")

    monkeypatch.setattr(harness, "run_child", changed)
    with pytest.raises(ValueError, match="source"):
        timing.run(gallery)
    assert gallery.out.read_bytes() == data


def test_timeout_without_kernel_and_legacy_report(gallery, monkeypatch):
    def timeout(nb, scratch, *args, **kwargs):
        scratch.write_text(json.dumps({"type": "notebook", "notebook": nb.id, "status": "timeout"}))

    monkeypatch.setattr(harness, "run_child", timeout)
    timing.run(gallery)
    row = json.loads(gallery.out.read_text())
    assert row.pop("env_id") == intercept.fingerprint()["id"]
    gallery.out.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="environment"):
        timing.run(gallery)
    gallery.table_only = True
    timing.run(gallery)
    assert "example (timeout)" in gallery.out.with_suffix(".md").read_text()
