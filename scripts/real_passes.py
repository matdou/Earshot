"""Real recordings: what does our own tonal test see of each aircraft that really passed the microphone?

For each Eclipse pilot site (true position known; first hour of the daytime recording, scripts/fetch_eclipse_audio.py)
and the ADS-B traffic of the day:
  1. the recorder's clock offset, measured with our own test: the true start is scanned over +-`--scan` s around
     the file name's time and the offset with the most evidence (sum of z above 4 over the props in range) is
     compared with the intern's value (results/eclipse_pilot/recorder_offsets.csv, a different detector).
     Sign: offset = acoustic time minus ADS-B time, so true start = file time - offset;
  2. at the true place and the start given by `--offsets` (ours or the intern's), for every prop / helicopter that
     passes within `--r-max`: slant range, z at each timing shift, found or not, or why it was not tested;
  3. the loudness evidence of the jets (earshot.locate.jet_score).
Writes results/real_passes/passes.csv (one row per aircraft), sites.csv (one row per site), and prints the hit
rate by range. This is the measurement P(found | real aircraft at range r) the score needs, and the place to see
why a real flyby is missed.

Usage: python scripts/real_passes.py [--day data/adsb_20240408_conus_low.parquet] [--sites 175,786] [--offsets ours]
"""
import argparse
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from earshot import evidence as ev  # noqa: E402
from earshot import locate as L  # noqa: E402
from earshot.adsb import engine_class, flights, load_box  # noqa: E402
from earshot.audio import Spectrogram  # noqa: E402
from earshot.loudness import Loudness  # noqa: E402
from earshot.terrain import elevation  # noqa: E402

O = np.array([0.0, 0.0, 1.5])


def evidence_at(sp, logpow, props, start):
    tested, _ = L.prop_tests(sp, logpow, props, O, start)
    return float(sum(max(0.0, e[1] - L.Z_FOUND) for e in tested)), tested


def one_pass(sp, logpow, seg, start, dur):
    """Row for one track piece at the true place: range, z per shift, or the reason it is not tested."""
    d = np.linalg.norm(seg.xyz - O, axis=1)
    k0 = int(np.argmin(d))
    h = float(seg.t[k0] + d[k0] / L.C - start)
    row = dict(hex=seg.hex, type=seg.type, cls=engine_class(seg.type), r=float(d[k0]), heard_s=h, n_pts=int(len(seg.t)),
               piece_s=float(seg.t[-1] - seg.t[0]), alt_m=float(seg.xyz[k0, 2]), tested=False, reason="", z=np.nan, shift=np.nan)
    if not (L.EDGE_S <= h <= dur - L.EDGE_S):
        row["reason"] = "closest approach outside the recording"
        return row
    tseg = L.trim(seg, O)
    if len(tseg.t) < 3:
        row["reason"] = "fewer than 3 track points"
        return row
    zs, r, base = L.flight_zs(sp, logpow, tseg, O, start)
    if not np.isfinite(base[0]):
        row["reason"] = "no baseline (fewer than 6 of the 8 ring views have 20 frames)"
        return row
    if not np.isfinite(zs).any():
        row["reason"] = "curve has fewer than 20 frames in the audible part"
        return row
    zs = np.where(np.isfinite(zs), zs, -np.inf)
    row.update(tested=True, z=float(zs.max()), shift=float(ev.SLACK_SHIFTS[int(np.argmax(zs))]), z0=float(zs[len(zs) // 2]),
               sd_ring=float(base[1]))
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", default="data/adsb_20240408_conus_low.parquet")
    ap.add_argument("--data", default="data/eclipse_pilot")
    ap.add_argument("--sites")
    ap.add_argument("--scan", type=float, default=80.0)
    ap.add_argument("--r-max", type=float, default=8000.0)
    ap.add_argument("--offsets", choices=("ours", "intern"), default="ours")
    ap.add_argument("--out", default="results/real_passes")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    sites = pd.read_csv("results/eclipse_pilot/sites.csv")
    offs = pd.read_csv("results/eclipse_pilot/recorder_offsets.csv").set_index("site").recorder_offset_s
    want = {int(x) for x in a.sites.split(",")} if a.sites else None
    rows, srows = [], []
    for _, s in sites.iterrows():
        esid = int(s.esid)
        name = f"ESID_{esid:04d}"
        wav = str(s.daytime_wav)[:-4]
        npz = Path(a.data) / f"ESID_{esid}" / f"{wav}_1h.npz"
        if (want and esid not in want) or not npz.is_file() or name not in offs.index:
            continue
        sp = Spectrogram.load(str(npz))
        logpow = np.log(np.maximum(sp.W, 1e-3))
        ld = Loudness.load(str(npz)[:-4] + "_loud.npz")
        dur = float(sp.t[-1])
        t0 = datetime.strptime(wav, "%Y%m%d_%H%M%S").replace(tzinfo=timezone.utc).timestamp()
        ground = float(elevation(s.lat, s.lon))
        segs = flights(load_box(a.day, s.lat, s.lon, 20.0, t0 - 600, t0 + dur + 600), s.lat, s.lon, 20.0, t0 - 600,
                       t0 + dur + 600, ground_m=ground, keep=("prop", "rotor", "unknown", "jet"))
        props = [x for x in segs if engine_class(x.type) != "jet"]
        jets = [x for x in segs if engine_class(x.type) == "jet"]
        near = L.near(props, O, L.PROP_R)
        scan = np.arange(-a.scan, a.scan + 1, 2.0)
        evs = np.array([evidence_at(sp, logpow, near, t0 - o)[0] for o in scan])
        ours = float(scan[int(np.argmax(evs))]) if evs.max() > 0 else float("nan")
        intern = float(offs[name])
        use = ours if (a.offsets == "ours" and np.isfinite(ours)) else intern
        start = t0 - use
        n0 = len(rows)
        for seg in props:
            if np.linalg.norm(seg.xyz - O, axis=1).min() <= a.r_max:
                rows.append(dict(site=name, **one_pass(sp, logpow, seg, start, dur)))
        mine = [r for r in rows[n0:] if r["tested"]]
        jl, nj, expl = L.jet_score(ld, jets, O, start)
        srows.append(dict(site=name, state=s.state, ground_m=ground, offset_ours=ours, offset_intern=intern, offset_used=use,
                          evidence_at_ours=float(evs.max()), evidence_at_intern=float(np.interp(intern, scan, evs)),
                          evidence_median=float(np.median(evs)), props_in_20km=len(props), jets_in_20km=len(jets),
                          tested=len(mine), found=sum(r["z"] > L.Z_FOUND for r in mine), loudness_peaks=int(len(ld.peaks)),
                          jets_in_range=nj, jet_llr=float(jl), jet_peaks_explained=float(expl)))
        print(f"{name} {s.state}: clock offset ours {ours:+.0f} s (evidence {evs.max():.1f}, median over the scan "
              f"{np.median(evs):.1f}), intern {intern:+.1f} s (evidence {np.interp(intern, scan, evs):.1f}); props tested "
              f"{len(mine)}, found {srows[-1]['found']}; jets {nj} in range, loudness llr {jl:+.1f} "
              f"({expl:.1f} of {len(ld.peaks)} peaks)", flush=True)
        pd.DataFrame(rows).to_csv(f"{a.out}/passes.csv", index=False)
        pd.DataFrame(srows).to_csv(f"{a.out}/sites.csv", index=False)
    df = pd.DataFrame(rows)
    if len(df):
        print("\nprops within range whose closest approach is inside the recording:")
        ins = df[df.reason != "closest approach outside the recording"]
        for lo, hi in ((0, 1000), (1000, 2000), (2000, 3000), (3000, 5000), (5000, 8000)):
            b = ins[(ins.r >= lo) & (ins.r < hi)]
            t = b[b.tested]
            print(f"  {lo / 1000:g}-{hi / 1000:g} km: {len(b)} aircraft, tested {len(t)}, found {(t.z > L.Z_FOUND).sum()}"
                  f" ({100 * (t.z > L.Z_FOUND).mean() if len(t) else 0:.0f} % of tested); not tested: "
                  f"{dict(b[~b.tested].reason.value_counts())}")


if __name__ == "__main__":
    main()
