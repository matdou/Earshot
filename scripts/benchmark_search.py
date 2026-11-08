"""Small deterministic, offline score benchmark; also writes a cProfile report.

Run: python scripts/benchmark_search.py --out results/performance/before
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from earshot.audio import Spectrogram
from earshot.loudness import Loudness
from earshot.physics import predict_log_freq, straight_track
from earshot.runtime import StageCache
from earshot.traffic import Segment
from tbd_search import full_score


def fixture():
    rng = np.random.default_rng(2026)
    f, t = np.arange(40., 450., .5), np.arange(0., 300., .5)
    W = rng.exponential(1., (len(f), len(t)))
    start = 1e9
    props = []
    for i, (cpa, speed, distance, f0) in enumerate(((90, 60, 700, 80), (220, 85, 1300, 100))):
        te, xyz = straight_track(speed, 500., distance, 800., dt=1.)
        if i:
            xyz[:, [0, 1]] = xyz[:, [1, 0]]
        seg = Segment(str(i), "C172", start + cpa + te, xyz, "adsb_icao")
        props.append(seg)
        lr = predict_log_freq(xyz, seg.t, np.array([0., 0., 1.5]), start + t)[0]
        for h in (1, 2):
            good = np.isfinite(lr)
            fi = np.rint((h * f0 * np.exp(lr[good]) - f[0]) / .5).astype(int)
            ti = np.where(good)[0]
            inside = (fi >= 0) & (fi < len(f))
            W[fi[inside], ti[inside]] += 12.
    sp = Spectrogram(f, t, W, W)
    # No jets are used; full_score still exercises the loudness interface.
    ld = Loudness(t, np.zeros_like(t), np.array([]))
    candidates = [(0., 0., 0.), (3000., 0., 0.), (-3000., 0., 0.),
                  (0., 3000., 0.), (0., -3000., 0.), (0., 0., 90.), (0., 0., -90.)]
    return sp, ld, props, start, candidates


def write_fixture(out):
    """Materialize the same case for real search CLI smoke tests (no network)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    sp, ld, props, start, _ = fixture()
    sp.save(out / "spec.npz")
    ld.save(out / "loudness.npz")
    frames, events = [], []
    lat0, lon0 = 40., -73.
    for i, seg in enumerate(props):
        frames.append(pd.DataFrame(dict(
            hex=seg.hex, type=seg.type, t=seg.t,
            lat=lat0 + np.rad2deg(seg.xyz[:, 1] / 6371000.),
            lon=lon0 + np.rad2deg(seg.xyz[:, 0] / (6371000. * np.cos(np.deg2rad(lat0)))),
            alt_baro_ft=seg.xyz[:, 2] / .3048, alt_geom_ft=seg.xyz[:, 2] / .3048, src="adsb_icao")))
        cpa, f0 = ((90., 80.), (220., 100.))[i]
        t = np.arange(cpa - 40, cpa + 41)
        lr = predict_log_freq(seg.xyz, seg.t, np.array([0., 0., 1.5]), start + t)[0]
        events.append(dict(t=t.tolist(), y=(np.log(f0) + lr).tolist(), t_cpa=cpa + 3,
                           t_cpa_sd=1., f0=f0, rms=.003, strength=10.))
    pd.concat(frames).to_parquet(out / "day.parquet", index=False)
    (out / "events.json").write_text(json.dumps(events))
    return start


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
        for rel_script, output in (("tbd_search.py", "tbd.json"), ("legacy/blind_time_search.py", "blind.json")):
            script = Path(rel_script).name
            target = out / script.removesuffix(".py")
            if script == "tbd_search.py":
                inputs = [str(data / "spec.npz"), str(data / "loudness.npz"), str(data / "day.parquet"),
                          "--dur", "300", "--n-short", "6"]
            else:
                inputs = [str(data / "events.json"), str(data / "day.parquet"),
                          "--spec", str(data / "spec.npz"), "--loudness", str(data / "loudness.npz"),
                          "--n-events", "2", "--n-screen", "6"]
            cmd = [sys.executable, str(Path(__file__).resolve().parent / rel_script), *inputs,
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
