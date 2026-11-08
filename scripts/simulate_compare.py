"""What would each candidate position have heard? Simulate it and compare with the real recording.

For each point (e.g. the truth and the search's answer), render a synthetic recording there with
scripts/synth_recording.py (the day's real ADS-B traffic, same renderer as the synthetic test cases), make its
spectrogram, and stack it under the real one. Similarity = correlation over time of the tonal activity: how many
spectrogram pixels stand more than LINE_DB above their frequency's median, per frame, smoothed over 5 s. It
ignores the exact frequency on purpose (the renderer draws each engine's rpm at random), and the threshold keeps
background noise out. Recall / precision: share of the real recording's busiest 10 % of time that the simulation
also has busy, and the reverse ("predicted but not heard").

Note: on a synthetic test case the recording was rendered at the truth by the same renderer, so the truth's
simulation is a near copy (different random seed): there the useful comparison is between candidates.

Usage:
  python scripts/simulate_compare.py --case results/e5c/case005_denver [--winner-from GITREV]
  python scripts/simulate_compare.py SPEC.npz DAY.parquet --point NAME LAT LON START [--point ...] --out PREFIX
  python scripts/simulate_compare.py --redraw PREFIX_plot.npz --out NEW.png [--cmap ...]   (no recomputation)
Writes PREFIX.png, PREFIX.json (similarities) and PREFIX_plot.npz (everything drawn).
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from earshot.audio import Spectrogram, from_file  # noqa: E402

FMIN, FMAX = 40.0, 450.0
LINE_DB = 12.0  # excess over the frequency's median counted as a tonal line pixel


def excess(sp):
    """Whitened excess power (dB above each frequency's median, clipped at 0) in FMIN-FMAX."""
    f, t, W = sp.window(0, sp.t[-1], FMIN, FMAX)
    db = 10 * np.log10(np.maximum(W, 1e-6))
    return f, t, np.clip(db - np.median(db, axis=1, keepdims=True), 0, 30)


def activity(x, dt_s):
    from scipy.ndimage import uniform_filter1d
    a = uniform_filter1d((x > LINE_DB).sum(0).astype(float), max(1, int(round(5 / dt_s))))
    return a - np.median(a)


def similarity(a, b, dt_s):
    """(correlation, recall, precision) of the tonal activity of two excess maps on the same frame grid."""
    n = min(a.shape[1], b.shape[1])
    ra, rb = activity(a[:, :n], dt_s), activity(b[:, :n], dt_s)
    c = float(np.corrcoef(ra, rb)[0, 1])
    busy_a, busy_b = ra > np.percentile(ra, 90), rb > np.percentile(rb, 90)
    return c, float((busy_a & busy_b).sum() / max(busy_a.sum(), 1)), float((busy_a & busy_b).sum() / max(busy_b.sum(), 1))


def save(path, f, t, panels):
    arrays = dict(f=f.astype(np.float32), t=t.astype(np.float32))
    meta = []
    for i, p in enumerate(panels):
        arrays[f"x{i}"] = p["x"].astype(np.float16)
        meta.append({k: p[k] for k in ("name", "title")})
    np.savez_compressed(path, meta=json.dumps(meta), **arrays)


def draw(path, png, width=16.0, row_height=3.4, dpi=110, cmap="magma", vmax=20.0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = np.load(path)
    meta = json.loads(str(d["meta"]))
    f, t = d["f"], d["t"]
    fig, axes = plt.subplots(len(meta), 1, figsize=(width, row_height * len(meta)), sharex=True, squeeze=False)
    for i, (ax, m) in enumerate(zip(axes[:, 0], meta)):
        x = d[f"x{i}"].astype(np.float32)
        ax.imshow(x, aspect="auto", origin="lower", cmap=cmap, vmin=0, vmax=vmax, extent=[t[0], t[-1], f[0], f[-1]])
        ax.set_ylabel("Hz")
        ax.set_title(m["title"], fontsize=9)
    axes[-1, 0].set_xlabel("time in recording (s)")
    fig.tight_layout()
    fig.savefig(png, dpi=dpi)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("spec", nargs="?")
    ap.add_argument("day", nargs="?")
    ap.add_argument("--case")
    ap.add_argument("--winner-from", help="git revision to read the case's tbd.json from (if the file was rerun)")
    ap.add_argument("--point", nargs=4, action="append", metavar=("NAME", "LAT", "LON", "START"), default=[])
    ap.add_argument("--out")
    ap.add_argument("--seed", type=int, help="renderer seed (default: the test case's own seed with --case, else 12345)")
    ap.add_argument("--redraw")
    ap.add_argument("--cmap", default="magma")
    ap.add_argument("--width", type=float, default=16.0)
    a = ap.parse_args()
    if a.redraw:
        draw(a.redraw, a.out, width=a.width, cmap=a.cmap)
        return
    if a.case:
        d = a.case.rstrip("/")
        t = json.load(open(d + ".json"))
        a.spec, a.day = f"{d}/spec.npz", a.day or "data/adsb_20250715_conus_low.parquet"
        if a.winner_from:
            tbd = json.loads(subprocess.check_output(["git", "show", f"{a.winner_from}:{d}/tbd/tbd.json"]))
        else:
            tbd = json.load(open(f"{d}/tbd/tbd.json"))
        w = tbd["best"]
        a.point = [("truth", t["lat"], t["lon"], t["start"]), ("answer", w["lat"], w["lon"], w["start"])] + a.point
        a.out = a.out or f"results/simulate/{os.path.basename(d)}"
        if a.seed is None:  # e5_blind_synthetic.py renders case k with --seed k
            a.seed = int(os.path.basename(d)[4:7])
    a.seed = 12345 if a.seed is None else a.seed
    pts = [(n, float(la), float(lo), float(s)) for n, la, lo, s in a.point]
    real = Spectrogram.load(a.spec)
    dur = float(real.t[-1])
    f, t_real, x_real = excess(real)
    # cut the day to the needed box and times, so the renderer does not load the whole country
    la = [p[1] for p in pts]
    lo = [p[2] for p in pts]
    pad = 20.0 / 111.0
    t0, t1 = min(p[3] for p in pts) - 600, max(p[3] for p in pts) + dur + 600
    df = pd.read_parquet(a.day, filters=[("lat", ">=", min(la) - pad), ("lat", "<=", max(la) + pad),
                                         ("lon", ">=", min(lo) - 2 * pad), ("lon", "<=", max(lo) + 2 * pad),
                                         ("t", ">=", t0), ("t", "<=", t1)])
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    synthetic = os.path.exists(os.path.join(os.path.dirname(os.path.abspath(a.spec)) + ".json"))  # e5c test case
    what = ("test recording: SYNTHETIC, rendered at the hidden truth by synth_recording.py (the search sees only this)"
            if synthetic else "real recording")
    panels = [dict(name="recording", x=x_real, title=f"{what} (dB above each frequency's median)")]
    res = []
    with tempfile.TemporaryDirectory() as tmp:
        sub = os.path.join(tmp, "day.parquet")
        df.to_parquet(sub)
        for name, plat, plon, st in pts:
            wav = os.path.join(tmp, f"{name}.wav")
            subprocess.run([sys.executable, f"{HERE}/synth_recording.py", sub, str(plat), str(plon), str(st), str(dur), wav,
                            "--seed", str(a.seed)], check=True, capture_output=True)
            fs, ts, xs = excess(from_file(wav))
            c, rec, prec = similarity(x_real, xs, t_real[1] - t_real[0])
            rendered = json.load(open(wav[:-4] + ".json"))
            n_close = sum(1 for r in rendered["rendered"] if r["cls"] != "jet" and r["rmin"] < 2500)
            res.append(dict(name=name, lat=plat, lon=plon, start=st, similarity=c, recall=rec, precision=prec, n_tonal=rendered["n_tonal"],
                            n_jets=rendered["n_jets"], props_within_2_5km=n_close))
            panels.append(dict(name=name, x=xs[:, :x_real.shape[1]],
                               title=f"simulated at {name} ({plat:.5f}, {plon:.5f}, start {st:.0f}): similarity to the recording "
                                     f"{c:.2f} (recall {rec:.2f}, precision {prec:.2f}); {rendered['n_tonal']} tonal, {rendered['n_jets']} jets, "
                                     f"{n_close} props < 2.5 km"))
    for r in res:
        print(f"{r['name']:10s} similarity {r['similarity']:.3f}  recall {r['recall']:.2f}  precision {r['precision']:.2f}  "
              f"tonal {r['n_tonal']} jets {r['n_jets']} props<2.5km {r['props_within_2_5km']}")
    save(a.out + "_plot.npz", f, t_real, panels)
    draw(a.out + "_plot.npz", a.out + ".png", width=a.width, cmap=a.cmap)
    json.dump(dict(spec=a.spec, seed=a.seed, points=res), open(a.out + ".json", "w"), indent=1)
    print(f"wrote {a.out}.png, {a.out}.json, {a.out}_plot.npz")


if __name__ == "__main__":
    main()
