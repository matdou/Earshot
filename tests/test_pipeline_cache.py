import json
from pathlib import Path
import subprocess
import sys
import wave

import numpy as np

from benchmark_search import write_fixture


def test_pipeline_reuses_features_and_invalidates_changed_search(tmp_path):
    start = write_fixture(tmp_path / "input")
    audio = tmp_path / "short.wav"
    samples = (np.random.default_rng(12).normal(size=30000) * 1000).astype("<i2")
    with wave.open(str(audio), "wb") as stream:
        stream.setparams((1, 2, 2000, len(samples), "NONE", "not compressed"))
        stream.writeframes(samples.tobytes())
    out = tmp_path / "pipeline"
    script = Path(__file__).resolve().parents[1] / "scripts" / "legacy" / "run_pipeline.py"
    cmd = [sys.executable, str(script), str(audio), str(tmp_path / "input" / "day.parquet"),
           "--center", "40", "-73", "--half-km", "4", "--t-from", str(start),
           "--t-to", str(start + 10), "--out", str(out)]
    first = subprocess.run(cmd, capture_output=True, text=True, check=True)
    assert "fewer than two usable events" in first.stdout  # child progress is visible
    assert json.loads((out / "result.json").read_text())["verdict"] == "insufficient events"
    subprocess.run(cmd, capture_output=True, text=True, check=True)
    stages = json.loads((out / "timings.json").read_text())["stages"]
    assert all(stage["status"] == "cached" for stage in stages[1:])
    cmd[cmd.index("--t-to") + 1] = str(start + 20)
    subprocess.run(cmd, capture_output=True, text=True, check=True)
    stages = json.loads((out / "timings.json").read_text())["stages"]
    assert all(stage["status"] == "cached" for stage in stages[1:-1])
    assert stages[-1]["stage"] == "blind place + time search"
    assert stages[-1]["status"] == "done"
