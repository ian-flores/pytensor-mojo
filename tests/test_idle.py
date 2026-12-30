"""Synthetic checks for the idle benchmark queue. Never run large fits in CI."""

import json
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "bench"))
import idle


def test_mac_power_and_input_must_be_known(monkeypatch):
    answers = {"pmset": "Now drawing from 'Battery Power'", "ioreg": '"HIDIdleTime" = 310000000000'}
    monkeypatch.setattr(idle, "output", lambda cmd, *args: answers[cmd])
    assert idle.idle_seconds() == 0
    answers["pmset"] = "Now drawing from 'AC Power'"
    assert idle.idle_seconds() == 310
    answers["ioreg"] += '\n"HIDIdleTime" = 1400000000'
    assert idle.idle_seconds() == 1.4
    answers["ioreg"] = ""
    assert idle.idle_seconds() == 0


@pytest.mark.parametrize("notebook", [False, True])
def test_recover_preserves_only_complete_records(tmp_path, notebook):
    records = tmp_path / "results.jsonl"
    first = b'{"type": "call"}\n{"type": "notebook"}\n'
    more = b'{"type": "call"}\n'
    records.write_bytes(first + more + b'{"type": "not')
    idle.recover(records, notebook)
    assert records.read_bytes() == (first if notebook else first + more)
    records.write_bytes(b'broken\n')
    with pytest.raises(json.JSONDecodeError):
        idle.recover(records, notebook)


def test_queue_resumes_only_interrupted_jobs_and_rejects_changed_code(monkeypatch, tmp_path):
    revision = "abc"
    monkeypatch.setattr(idle, "protocols", lambda out: {"one": ["a"], "two": ["b"]})
    monkeypatch.setattr(idle, "output", lambda *args: "" if "status" in args else revision)
    monkeypatch.setattr(idle, "ready", lambda: False)
    calls = []
    codes = iter([0, None, 1, 0])

    def run(cmd, log):
        calls.append(cmd)
        return next(codes)

    monkeypatch.setattr(idle, "run_job", run)
    idle.queue(tmp_path, once=True)
    assert not calls
    monkeypatch.setattr(idle, "ready", lambda: True)
    with pytest.raises(SystemExit, match="Failed protocols: two"):
        idle.queue(tmp_path, once=True)
    assert calls == [["a"], ["b"], ["b"]]
    idle.queue(tmp_path, once=True)
    state = json.loads((tmp_path / "queue.json").read_text())
    assert state["finished"] == ["one", "two"]
    assert state["status"] == "finished"
    assert calls[-1] == ["b"] and len(calls) == 4
    revision = "other"
    with pytest.raises(SystemExit, match="revision changed"):
        idle.queue(tmp_path, once=True)


def test_queue_protocols_have_distinct_raw_paths(tmp_path):
    jobs = idle.protocols(tmp_path)
    assert "--resume" in jobs["posteriordb"]
    assert jobs["five"][-1] == tmp_path / "five.jsonl"
    assert jobs["eight"][-1] == tmp_path / "eight.jsonl"
    assert "--as-written-only" in jobs["pmf"]
    assert jobs["gallery"][-1] != jobs["pmf"][-1]

def test_queue_skips_dependents_and_continues_after_failure(monkeypatch, tmp_path):
    jobs = {"stan-check": ["check"], "eight": ["run"], "eight-table": ["table"], "gallery": ["next"]}
    monkeypatch.setattr(idle, "protocols", lambda out: jobs)
    monkeypatch.setattr(idle, "output", lambda *args: "" if "status" in args else "abc")
    monkeypatch.setattr(idle, "ready", lambda: True)
    monkeypatch.setattr(idle, "run_job", lambda cmd, log: int(cmd == ["check"]))
    with pytest.raises(SystemExit, match="stan-check"):
        idle.queue(tmp_path, once=True)
    state = json.loads((tmp_path / "queue.json").read_text())
    assert state["failures"] == {"stan-check": 1}
    assert state["finished"] == ["gallery"]


def test_large_only_queue_keeps_idle_checks_and_resumes_its_own_selection(monkeypatch, tmp_path):
    monkeypatch.setattr(idle, "output", lambda *args: "" if "status" in args else "abc")
    monkeypatch.setattr(idle, "ready", lambda: False)
    calls = []
    monkeypatch.setattr(idle, "run_job", lambda cmd, log: calls.append(cmd) or 0)
    idle.queue(tmp_path, once=True, large_only=True)
    assert not calls
    monkeypatch.setattr(idle, "ready", lambda: True)
    idle.queue(tmp_path, once=True, large_only=True)
    idle.queue(tmp_path, once=True, large_only=True)
    assert calls == [idle.protocols(tmp_path)["large"]]
    assert json.loads((tmp_path / "queue.json").read_text())["finished"] == ["large"]
    with pytest.raises(SystemExit, match="selection changed"):
        idle.queue(tmp_path, once=True)


def test_old_full_queue_does_not_become_a_large_only_run(monkeypatch, tmp_path):
    monkeypatch.setattr(idle, "output", lambda *args: "abc")
    (tmp_path / "queue.json").write_text(json.dumps({"revision": "abc", "finished": ["large"]}))
    with pytest.raises(SystemExit, match="selection changed"):
        idle.queue(tmp_path, once=True, large_only=True)
