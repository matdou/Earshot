import json
import sys

import pytest

from benchmark_search import write_fixture
import blind_time_search
import tbd_search
from earshot.runtime import StageCache


@pytest.mark.parametrize("module, result_name", [(tbd_search, "tbd.json"), (blind_time_search, "blind.json")])
def test_real_search_resumes_and_matches_uncached(tmp_path, monkeypatch, module, result_name):
    start = write_fixture(tmp_path / "input")
    root = tmp_path / "input"
    out = tmp_path / "out"
    if module is tbd_search:
        inputs = [str(root / "spec.npz"), str(root / "loudness.npz"), str(root / "day.parquet"),
                  "--dur", "300", "--n-short", "6", "--keep-cache"]
        interrupt_label = "score candidate 2/"
    else:
        inputs = [str(root / "events.json"), str(root / "day.parquet"), "--spec", str(root / "spec.npz"),
                  "--loudness", str(root / "loudness.npz"), "--n-screen", "6", "--n-events", "2"]
        interrupt_label = "screen candidate 2/"
    argv = [module.__file__, *inputs, "--center", "40", "-73", "--half-km", "4",
            "--t-from", str(start - 10), "--t-to", str(start + 10), "--elev", "0",
            "--n-refine", "1", "--out", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    original_run = StageCache.run

    def interrupt(self, label, *args, **kwargs):
        if label.startswith(interrupt_label):
            raise KeyboardInterrupt
        return original_run(self, label, *args, **kwargs)

    monkeypatch.setattr(StageCache, "run", interrupt)
    with pytest.raises(KeyboardInterrupt):
        module.main()
    monkeypatch.setattr(StageCache, "run", original_run)
    module.main()
    resumed = json.loads((out / result_name).read_text())
    stages = json.loads((out / "timings.json").read_text())["stages"]
    assert any(s["status"] == "cached" for s in stages)
    assert any(s["status"] == "done" and "candidate" in s["stage"] for s in stages)
    module.main()
    stages = json.loads((out / "timings.json").read_text())["stages"]
    assert all(s["status"] == "cached" for s in stages[1:])
    monkeypatch.setattr(sys, "argv", [*argv, "--no-cache"])
    module.main()
    fresh = json.loads((out / result_name).read_text())
    for value in (fresh, resumed):
        value.pop("runtime_s")
        value.pop("timings", None)
    # JSON comparison also handles matching undetermined p-values (NaN).
    assert json.dumps(fresh, sort_keys=True) == json.dumps(resumed, sort_keys=True)
