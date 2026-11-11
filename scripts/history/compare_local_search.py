"""T1 acceptance check: dense local search (base branch) vs two-stage local search, on identical inputs.

For each synthetic E5 case that the full pipeline locates (Chicago, Phoenix, Wichita), the recording is
re-rendered with scripts/synth_recording.py (same truth, seed and day). Both searches then start from the same
points: the 500 m shortlist cell nearest the truth, and cells 1.5-2.1 km away from it (the true area can be up
to ~3 km from a shortlisted cell), with the start snapped to the 10 s shortlist step. Reported per run: error to
the truth (m), start error (s), score and number of full_score calls.

Limitations, stated in the output too: (1) if the AeroSonicDB no-aircraft clips are not on disk
(data/aerosonicdb/audio/0), the background is the generator's pink noise only, so the audio is not the
recording the e5c pipeline run used and errors are not comparable with results/e5c; (2) the starts are chosen
around the truth, not taken from the shortlist; (3) this is not scripts/history/benchmark.py (needs results/e5c/*/spec.npz).

Usage: python scripts/history/compare_local_search.py DAY.parquet --out results/performance/t1_compare
"""
import argparse
import csv
import glob
import json
import os
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.dirname(HERE)
ROOT = os.path.dirname(SCRIPTS)
sys.path.insert(0, ROOT)
sys.path.insert(0, SCRIPTS)
sys.path.insert(0, HERE)
import tbd_search  # noqa: E402
from tbd_search import DENSE_DTS, DENSE_HALF, DENSE_STEP, full_score, near, refine  # noqa: E402

CASES = [(4, "case004_chicago", "chicago"), (6, "case006_phoenix", "phoenix"), (8, "case008_wichita_ks", "wichita_ks")]
START_OFFSETS = [(0.0, 0.0), (1500.0, 0.0), (0.0, -2000.0), (-1500.0, 1500.0)]


def dense_local_search(sp, logpow, ld, props, jets, center, T0, bases=None, p_chance=None, n_seeds=3):
    """local_search as on the base branch (claude/focused-pasteur-t7yn72 at dc7568c): full 250 m grid."""
    reach = float(np.hypot(DENSE_HALF, DENSE_HALF)) + 1000.0
    props = near(props, center, reach + 9000.0)
    jets = near(jets, center, reach + 3000.0)
    if bases is None:
        _, _, bases = full_score(sp, logpow, ld, props, jets, np.r_[center[0], center[1], 1.5], T0, p_chance=p_chance)
    offs = np.arange(-DENSE_HALF, DENSE_HALF + 1, DENSE_STEP)
    pts = []
    for dx in offs:
        for dy in offs:
            for d in DENSE_DTS:
                O = np.array([center[0] + dx, center[1] + dy, 1.5])
                pts.append((full_score(sp, logpow, ld, props, jets, O, T0 + d, bases=bases, p_chance=p_chance)[0], O, T0 + d))
    pts.sort(key=lambda z: -z[0])
    fin = [refine(sp, logpow, ld, props, jets, O, t, p_chance=p_chance) for _, O, t in pts[:n_seeds]]
    return max(fin, key=lambda z: z[0])


def render(day, truth, k, wav):
    import synth_recording
    clips = bool(glob.glob("data/aerosonicdb/audio/0/*.wav"))
    orig_bg, orig_elev = synth_recording.background, synth_recording.elevation
    synth_recording.elevation = lambda lat, lon: truth["ground_m"]  # value recorded in the truth file
    if not clips:  # same generator minus the real background clips
        def pink_only(n, rng, **kw):
            spec = np.fft.rfft(rng.normal(size=n))
            f = np.fft.rfftfreq(n, 1 / synth_recording.FS)
            spec /= np.sqrt(np.maximum(f, 20.0))
            pink = np.fft.irfft(spec, n)
            pink /= np.std(pink)
            level = 10 ** (np.interp(np.arange(n), np.linspace(0, n, 12), rng.normal(0, 1.5, 12)) / 20)
            return pink * level + 0.05 * rng.normal(size=n)
        synth_recording.background = pink_only
    argv = sys.argv
    sys.argv = ["synth_recording.py", day, str(truth["lat"]), str(truth["lon"]), str(truth["start"]),
                str(truth["dur"]), wav, "--seed", str(k)]
    try:
        synth_recording.main()
    finally:
        sys.argv = argv
        synth_recording.background, synth_recording.elevation = orig_bg, orig_elev
    return clips


def counted(fn, *args):
    calls = [0]
    orig = tbd_search.full_score

    def wrap(*a, **kw):
        calls[0] += 1
        return orig(*a, **kw)
    tbd_search.full_score = wrap
    globals()["full_score"] = wrap
    try:
        tic = time.perf_counter()
        out = fn(*args)
        return out, calls[0], time.perf_counter() - tic
    finally:
        tbd_search.full_score = orig
        globals()["full_score"] = orig


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("day")
    ap.add_argument("--out", required=True)
    ap.add_argument("--synthetic-dir", default="results/e5c")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    from e2_real_traffic import REGIONS
    from earshot.adsb import engine_class, flights, load_day
    from earshot.audio import decode, from_file
    from earshot.loudness import Loudness
    from earshot.traffic import project
    df = load_day(a.day)
    rows = []
    for k, name, reg in CASES:
        truth = json.load(open(f"{a.synthetic_dir}/{name}.json"))
        with tempfile.TemporaryDirectory() as tmp:
            wav = f"{tmp}/{name}.wav"
            clips = render(a.day, truth, k, wav)
            sp = from_file(wav)
            ld = Loudness.from_audio(decode(wav, 8000), 8000)
        logpow = np.log(np.maximum(sp.W, 1e-3))
        lat0, lon0, elev = REGIONS[reg]
        t_from = truth["start"] - 3600.0
        segs = flights(df, lat0, lon0, 30.0, t_from - 400, truth["start"] + 3600.0 + truth["dur"] + 400, ground_m=elev,
                       keep=("prop", "rotor", "unknown", "jet"))
        props = [s for s in segs if engine_class(s.type) != "jet"]
        jets = [s for s in segs if engine_class(s.type) == "jet"]
        tx, ty = project(np.array([truth["lat"]]), np.array([truth["lon"]]), lat0, lon0)
        true_xy = np.array([tx[0], ty[0]])
        T0 = float(t_from + np.round((truth["start"] - t_from) / 10.0) * 10.0)
        for ox, oy in START_OFFSETS:
            center = np.round((true_xy + [ox, oy]) / 500.0) * 500.0
            _, _, bases = full_score(sp, logpow, ld, props, jets, np.r_[center, 1.5], T0)
            for method, fn in (("dense", dense_local_search), ("two_stage", tbd_search.local_search)):
                (sc, O, T, _), n_calls, secs = counted(fn, sp, logpow, ld, props, jets, center, T0, bases)
                row = dict(case=name, start_dist_m=round(float(np.linalg.norm(center - true_xy))), method=method,
                           err_m=round(float(np.linalg.norm(O[:2] - true_xy)), 1), start_err_s=round(float(T - truth["start"]), 1),
                           score=round(float(sc), 2), full_score_calls=n_calls, seconds=round(secs, 1), real_clips=clips)
                rows.append(row)
                print(json.dumps(row), flush=True)
    with open(f"{a.out}/compare.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lines = ["| case | start dist (m) | dense err (m) | two-stage err (m) | dense dt (s) | two-stage dt (s) | dense score |"
             " two-stage score | dense calls | two-stage calls |", "|---|---|---|---|---|---|---|---|---|---|"]
    for i in range(0, len(rows), 2):
        d, t = rows[i], rows[i + 1]
        lines.append(f"| {d['case']} | {d['start_dist_m']} | {d['err_m']} | {t['err_m']} | {d['start_err_s']:+} | "
                     f"{t['start_err_s']:+} | {d['score']} | {t['score']} | {d['full_score_calls']} | {t['full_score_calls']} |")
    open(f"{a.out}/compare.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
