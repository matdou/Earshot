"""Real flybys: is an aircraft that the tracks put at distance r found in the recording?

One row per propeller aircraft or helicopter tested at the public sites that the method places
(scripts/eclipse_joint.py; `docs/data_science.md` 4.8), for the binary choice model "found / not found".
The place is not surveyed, so it is chosen without the hour being measured: for each hour, the best place of the
other hours' summed map on a fine grid (50 m, 600 m around the all-hours place of the coarse map). An hour's own
audio therefore plays no part in where its aircraft are tested from, and a chance match cannot pick its own place.
For comparison each aircraft is also tested from the all-hours best place (`found_all`), which is biased upwards.

Columns: site, hour, hex, type, kind (ICAO Doc 8643 description, e.g. L1P), range_m (slant range at closest
approach), alt_m (above ground), speed_ms, z (best over timing shifts), shift_s, found (z > 4), found_all,
elev_deg (elevation angle of the aircraft seen from the place at closest approach, atan(height / ground range)),
bg_logpow (background of the hour: median over frames of the mean log power in BG_BAND_HZ, the band the tonal
test reads: f0 50-300 Hz and its second harmonic).
Writes results/real_flybys/flybys.csv and places.json (offsets in metres from the reported coordinates).

Usage: python scripts/real_flybys.py [--sites 912,756,917,910,755,921] [--procs 4]
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import eclipse_joint as J  # noqa: E402
from earshot import evidence as ev  # noqa: E402
from earshot import locate as L  # noqa: E402
from earshot.adsb import _load_icao_table  # noqa: E402


def kind(type_code):
    """ICAO description of a type: L1P = landplane, 1 piston engine; L2T = twin turboprop; H1T = turbine helicopter."""
    rec = _load_icao_table().get((type_code or "").strip().upper())
    return f"{rec[2]}{rec[1]}{rec[0]}" if rec else ""


BG_BAND_HZ = (50.0, 600.0)


def background(k):
    """Background level of hour k: median over frames of the mean log power in BG_BAND_HZ."""
    p = J.P[k]
    m = (p["sp"].f >= BG_BAND_HZ[0]) & (p["sp"].f <= BG_BAND_HZ[1])
    return round(float(np.median(p["logpow"][m].mean(0))), 3)


def tests(k, O, clock):
    """The aircraft tested in hour k from O: one dict per aircraft."""
    p = J.P[k]
    start = p["t0"] + clock
    rows = {}
    for e in L.prop_tests(p["sp"], p["logpow"], p["props"], O, start)[0]:
        typ, rest = e[3].split(":", 1)
        hx = rest.split("@")[0]
        seg = min((s for s in p["props"] if s.hex == hx), key=lambda s: np.linalg.norm(s.xyz - O, axis=1).min())
        i = int(np.argmin(np.linalg.norm(seg.xyz - O, axis=1)))
        j0, j1 = max(0, i - 5), min(len(seg.t) - 1, i + 5)
        v = float(np.linalg.norm(seg.xyz[j1] - seg.xyz[j0]) / max(1.0, seg.t[j1] - seg.t[j0]))
        dv = seg.xyz[i] - O
        rows[e[4]] = dict(hex=hx, type=typ, kind=kind(typ), range_m=round(float(e[2])), alt_m=round(float(seg.xyz[i, 2])), speed_ms=round(v, 1),
                          z=round(float(e[1]), 2), shift_s=float(ev.SLACK_SHIFTS[int(np.argmax(e[5]))]), found=int(e[1] > L.Z_FOUND),
                          elev_deg=round(float(np.degrees(np.arctan2(dv[2], np.hypot(dv[0], dv[1])))), 1))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sites", default="912,756,917,910,755,921")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--out", default="results/real_flybys")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    pf = f"{a.out}/places.json"
    places = json.load(open(pf)) if os.path.exists(pf) else {}
    out = []
    for site in [int(x) for x in a.sites.split(",")]:
        res = json.load(open(f"results/eclipse_joint/ESID_{site:04d}.json"))
        clock, cx, cy = res["clock_s"], res["all"]["x"], res["all"]["y"]
        J.P.clear()
        J.load_pieces(site)
        n = len(J.P)
        if str(site) not in places:
            xs = np.arange(-600.0, 601.0, 50.0)
            grid = np.array([(cx + x, cy + y) for y in xs for x in xs])
            with mp.get_context("fork").Pool(a.procs) as pool:
                M = J.maps(pool, grid, clock)
            tot = M.sum(0)
            places[str(site)] = dict(clock_s=clock, all=grid[int(np.argmax(tot))].tolist(), all_score=float(tot.max()),
                                     without=[grid[int(np.argmax(tot - M[k]))].tolist() for k in range(n)])
            json.dump(places, open(pf, "w"), indent=1)
        pl = places[str(site)]
        for k in range(n):
            bg = background(k)
            loo = tests(k, np.array(pl["without"][k] + [1.5]), clock)
            al = tests(k, np.array(pl["all"] + [1.5]), clock)
            for src, r in loo.items():
                el = r.pop("elev_deg")
                out.append(dict(site=site, hour="ABCDEFGH"[k], **r, found_all=al[src]["found"] if src in al else -1, elev_deg=el, bg_logpow=bg))
        d = pd.DataFrame([r for r in out if r["site"] == site])
        print(f"{site}: {len(d)} aircraft tested, {int(d.found.sum())} found (from the all-hours place: {int((d.found_all == 1).sum())}); "
              f"places without each hour within {max(np.hypot(*(np.array(w) - pl['all'])) for w in pl['without']):.0f} m of the all-hours place", flush=True)
    pd.DataFrame(out).to_csv(f"{a.out}/flybys.csv", index=False)


if __name__ == "__main__":
    main()
