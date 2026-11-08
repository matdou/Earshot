"""Score candidate (place, start) pairs with every evidence term: Doppler fit (with an error floor
for model error), jet loudness timing, and silence of loud nearby props.

Usage: python scripts/legacy/score_candidates_full.py OUT.json LOG [LOG ...] --events E.json --day D.parquet
           --spec SPEC_LOW.npz --loudness L.npz --center LAT LON [--sigma 0.01 --p 2 --c 346]
           [--truth LAT LON START]
"""
import argparse, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.dirname(HERE)
sys.path.insert(0, os.path.dirname(SCRIPTS))
sys.path.insert(0, SCRIPTS)
sys.path.insert(0, HERE)
import locate_recording as LR  # noqa: E402
from earshot.adsb import flights, load_day  # noqa: E402
from earshot.audio import Spectrogram  # noqa: E402
from earshot.loudness import Loudness, score as loud_score  # noqa: E402
from earshot.search import SearchConfig, locate  # noqa: E402
from earshot.traffic import project  # noqa: E402
from rescore_negative import _trim, heard  # noqa: E402
from earshot.trackscore import flight_evidence  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("logs", nargs="+")
ap.add_argument("--events", required=True); ap.add_argument("--day", required=True)
ap.add_argument("--spec", required=True); ap.add_argument("--loudness", required=True)
ap.add_argument("--center", nargs=2, type=float, required=True)
ap.add_argument("--sigma", type=float, default=0.01); ap.add_argument("--p", type=int, default=2)
ap.add_argument("--rpm-tau", type=float, default=None); ap.add_argument("--c", type=float, default=346.0)
ap.add_argument("--rpm-tau-phase", nargs=2, type=float, help="rpm prior for cruising and manoeuvring flights")
ap.add_argument("--truth", nargs=3, type=float)
ap.add_argument("--tbd-reward", type=float, default=0.0, help="score per extra prop flight whose curve lights up (z > --tbd-z)")
ap.add_argument("--tbd-z", type=float, default=4.0)
a = ap.parse_args()
LR.SIGMA_FLOOR = a.sigma
evs = LR.load_events(a.events); dur = max(max(e["t"]) for e in evs) + 60
ev_t = [e["t_cpa"] for e in evs]
df = load_day(a.day); lat0, lon0 = a.center
sp = Spectrogram.load(a.spec); ld = Loudness.load(a.loudness)
LOGPOW = np.log(np.maximum(sp.W, 1e-3))
cfg = SearchConfig(p=a.p, rpm_tau=a.rpm_tau, c=a.c, r_max=9000, r_pd=3000,
                   rpm_tau_phase=tuple(a.rpm_tau_phase) if a.rpm_tau_phase else None)
cands = []
if a.truth:
    cands.append(dict(label="TRUTH", lat=a.truth[0], lon=a.truth[1], start=a.truth[2]))
for lg in a.logs:
    for line in open(lg):
        if line.startswith('{"score"'):
            r = json.loads(line)
            cands.append(dict(label=f"{r.get('err_m', 0) / 1000:.1f}km {r.get('start_err_s', 0):+.0f}s", lat=r["lat"], lon=r["lon"], start=r["start"]))
out = []
for c in cands:
    x, y = project(np.array([c["lat"]]), np.array([c["lon"]]), lat0, lon0)
    best = (-1e9, None, None)
    for d in (-4, -2, 0, 2, 4):
        T = c["start"] + d
        segs = flights(df, lat0, lon0, 80, T - 120, T + dur, ground_m=10)
        r = locate(LR.curves_at(evs, T), segs, T, T + dur, 1000.0, cfg, center=(x[0], y[0]))
        if r["score"] > best[0]:
            best = (r["score"], r["xy"], T)
    O = np.array([best[1][0], best[1][1], 1.5]); T = best[2]
    jets = flights(df, lat0, lon0, 80, T - 300, T + dur + 300, ground_m=10, keep=("jet",))
    ls, hits, misses = loud_score(ld, jets, O, T, c=a.c)
    loud = flights(df, lat0, lon0, 80, T - 120, T + dur + 60, ground_m=10, keep=("prop", "rotor"))
    missing = 0
    for s in loud:
        if np.linalg.norm(s.xyz[:, :2] - O[:2], axis=1).min() > 2500:
            continue
        ok, rmin, h = heard(sp, s, O, T, a.c)
        if ok is None or rmin > 2500 or any(abs(h - t) < 60 for t in ev_t):
            continue
        missing += (not ok)
    sil = -20.0 * missing
    tbd, found = 0.0, []
    if a.tbd_reward > 0:
        logpow = LOGPOW
        for s in flights(df, lat0, lon0, 80, T - 300, T + dur + 300, ground_m=10, keep=("prop", "rotor", "unknown")):
            if np.linalg.norm(s.xyz[:, :2] - O[:2], axis=1).min() > 9000:
                continue
            z, rmin = flight_evidence(sp, logpow, _trim(s, O, 400), O, T, c=a.c)
            k = int(np.argmin(np.linalg.norm(s.xyz - O, axis=1)))
            h = s.t[k] + rmin / a.c - T if np.isfinite(rmin) else np.nan
            if np.isfinite(z) and z > a.tbd_z and not any(abs(h - t) < 60 for t in ev_t):
                found.append(f"{s.type}@{rmin:.0f}m z{z:.1f}")
        tbd = a.tbd_reward * len(found)
    row = dict(label=c["label"], total=best[0] + ls + sil + tbd, doppler=best[0], loudness=ls,
               jets_on_peak=f"{hits}/{hits + misses}", silence=sil, extra_flybys=found, tbd=tbd)
    out.append(row)
    print(json.dumps(row), flush=True)
out.sort(key=lambda r: -r["total"])
json.dump(out, open(a.out, "w"), indent=1)
from earshot.verdict import verdict  # noqa: E402
w = out[0]
null = [r["total"] for r in out[1:] if not (r["label"] == "TRUTH" or r["label"].startswith("0.") or w["label"] == "TRUTH" and r["label"].startswith("0."))]
lab, p, gap, lam = verdict(w["total"], null, n_tail=min(20, len(null)))
print(f"\nVERDICT {lab}  p={p:.4f}  gap {gap:.1f}  tail rate {lam:.3f}  (null n={len(null)})")
print("\nRANKING")
for i, r in enumerate(out[:10]):
    print(f"{i + 1:2d}. {r['label']:16s} total {r['total']:7.1f}  doppler {r['doppler']:7.1f}  loudness {r['loudness']:+6.1f} ({r['jets_on_peak']})  silence {r['silence']:+5.0f}  extra {r.get('tbd', 0):+4.0f} {r.get('extra_flybys', [])[:2]}")
