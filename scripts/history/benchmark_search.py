"""Small deterministic, offline score benchmark; also writes a cProfile report.

Run: python scripts/history/benchmark_search.py --out results/performance/before
This is a numerical/performance fixture, not evidence of real-world accuracy.
"""
import argparse
import cProfile
import json
from pathlib import Path
import pstats
import subprocess
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from earshot.audio import Spectrogram
from earshot.runtime import StageCache
from tbd_search import full_score
from tests.helpers import fixture, write_fixture


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--search", action="store_true", help="also time both search CLIs cold and warm")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sp, ld, props, start, candidates = fixture()
    logpow = np.log(np.maximum(sp.W, 1e-3))

    def score_all():
        return [full_score(sp, logpow, ld, props, [], np.array([x, y, 1.5]), start + dt)[0]
                for x, y, dt in candidates]

    elapsed = []
    for _ in range(a.repeat):
        tic = time.perf_counter()
        scores = score_all()
        elapsed.append(time.perf_counter() - tic)
    profiler = cProfile.Profile()
    profiler.runcall(score_all)
    profiler.dump_stats(out / "score.prof")
    with (out / "profile.txt").open("w") as stream:
        pstats.Stats(profiler, stream=stream).strip_dirs().sort_stats("cumulative").print_stats(25)
    cache = StageCache(out / "cache", parameters={"fixture_seed": 2026})
    cached_scores = cache.run("score seven candidates", score_all)
    cache.run("score seven candidates", score_all)
    assert scores == cached_scores
    result = dict(seconds=elapsed, median_seconds=float(np.median(elapsed)), scores=scores,
                  winner=int(np.argmax(scores)), candidates=candidates,
                  cached_stages=cache.timings)
    if a.search:
        data = out / "input"
        write_fixture(data)
        result["searches"] = {}
        for script, output in (("tbd_search.py", "tbd.json"), ("blind_time_search.py", "blind.json")):
            target = out / script.removesuffix(".py")
            if script == "tbd_search.py":
                inputs = [str(data / "spec.npz"), str(data / "loudness.npz"), str(data / "day.parquet"),
                          "--dur", "300", "--n-short", "6"]
            else:
                inputs = [str(data / "events.json"), str(data / "day.parquet"),
                          "--spec", str(data / "spec.npz"), "--loudness", str(data / "loudness.npz"),
                          "--n-events", "2", "--n-screen", "6"]
            cmd = [sys.executable, str(Path(__file__).with_name(script)), *inputs,
                   "--center", "40", "-73", "--half-km", "4", "--elev", "0",
                   "--t-from", str(start - 10), "--t-to", str(start + 10), "--n-refine", "1", "--out", str(target)]
            runs = []
            for label in ("first", "repeat"):
                tic = time.perf_counter()
                with (out / f"{script}.{label}.log").open("w") as stream:
                    subprocess.run(cmd, check=True, stdout=stream)
                seconds = time.perf_counter() - tic
                summary = json.loads((target / output).read_text())
                summary.pop("runtime_s")
                summary.pop("timings", None)
                runs.append(dict(seconds=seconds, result=summary,
                                 timings=json.loads((target / "timings.json").read_text())))
            assert json.dumps(runs[0]["result"], sort_keys=True) == json.dumps(runs[1]["result"], sort_keys=True)
            result["searches"][script] = runs
    (out / "benchmark.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
