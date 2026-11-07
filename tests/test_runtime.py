import json

import pytest

import earshot.runtime as runtime


def test_cache_invalidates_inputs_parameters_and_code(tmp_path, monkeypatch):
    source = tmp_path / "input"
    source.write_text("original")
    calls = []

    def compute():
        calls.append(1)
        return {"value": len(calls)}

    def cache(parameters=None):
        return runtime.StageCache(tmp_path / "out", [source], parameters)

    assert cache().run("score", compute) == {"value": 1}
    assert cache().run("score", compute) == {"value": 1}
    source.write_text("modified")  # same byte length: hash must detect content changes
    assert cache().run("score", compute) == {"value": 2}
    assert cache({"threshold": 2}).run("score", compute) == {"value": 3}
    monkeypatch.setattr(runtime, "code_signature", lambda: "different version")
    assert cache().run("score", compute) == {"value": 4}


def test_interruption_preserves_completed_stages(tmp_path):
    cache = runtime.StageCache(tmp_path)
    cache.run("first candidate", lambda: 12)

    def interrupted():
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        cache.run("second candidate", interrupted)
    assert json.loads((tmp_path / "timings.json").read_text())["stages"][-1]["status"] == "failed"
    resumed = runtime.StageCache(tmp_path)
    assert resumed.run("first candidate", lambda: pytest.fail("recomputed completed work")) == 12
    assert resumed.run("second candidate", lambda: 23) == 23


def test_corrupt_checkpoint_and_modified_artifact_are_rebuilt(tmp_path):
    cache = runtime.StageCache(tmp_path)
    assert cache.run("score", lambda: 1) == 1
    next((tmp_path / ".cache").glob("*.pkl")).write_bytes(b"broken")
    assert cache.run("score", lambda: 2) == 2
    artifact = tmp_path / "output.txt"
    calls = []

    def produce():
        calls.append(1)
        artifact.write_text("expected")

    cache.artifact("artifact", artifact, produce)
    cache.artifact("artifact", artifact, produce)
    artifact.write_text("tampered")
    cache.artifact("artifact", artifact, produce)
    assert len(calls) == 2
    assert artifact.read_text() == "expected"


def test_no_cache_bypasses_existing_entries(tmp_path):
    runtime.StageCache(tmp_path).run("score", lambda: 1)
    assert runtime.StageCache(tmp_path, enabled=False).run("score", lambda: 2) == 2
    assert runtime.StageCache(tmp_path).run("score", lambda: 3) == 1
