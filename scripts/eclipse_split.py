"""Real public recordings without a trusted position: locate on one half hour, confirm on the other.

The Eclipse Soundscapes coordinates are volunteer-entered and can be kilometres off (docs/data_science.md 4.7), so
they cannot serve as truth. But a recorder does not move: a place found from the aircraft of one half hour can be
tested on the aircraft of the next, which are different aircraft. For each site (first hour of the daytime
recording, scripts/fetch_eclipse_audio.py), both ways round:
  1. search half A within `--radius-km` of the reported coordinates, start within +-60 s of the file's time
     (earshot.locate.search): a place and a clock offset;
  2. verify that place and clock offset on half B (earshot.cli.verify: the claim ranked against 150 wrong times
     and 150 wrong places on half B, --pos-tol 100 --time-tol 2). Half B played no part in choosing the claim,
     so its p-value is an honest test of the location.
Also reported: the distance between the places found from A and from B, and from each to the reported coordinates.
Writes results/eclipse_split/<site>.json and prints one line per site.

Usage: python scripts/eclipse_split.py [--sites 912,755] [--day data/adsb_20240408_conus_low.parquet]
"""
import argparse
import contextlib
import io
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from earshot import cli  # noqa: E402
from earshot import locate as L  # noqa: E402
from earshot.audio import Spectrogram  # noqa: E402
from earshot.loudness import Loudness  # noqa: E402


def halves(npz, work, parts=2):
    """Write the recording cut into `parts` equal pieces as recording directories; returns [(dir, offset of its
    first sample in the file, its length)]."""
    sp = Spectrogram.load(str(npz))
    ld = Loudness.load(str(npz)[:-4] + "_loud.npz")
    edges = np.linspace(0.0, float(sp.t[-1]) + 1.0, parts + 1)
    out = []
    for name, lo, hi in [("ABCDEFGH"[i], edges[i], edges[i + 1]) for i in range(parts)]:
        d = work / name
        d.mkdir(parents=True, exist_ok=True)
        m = (sp.t >= lo) & (sp.t < hi)
        Spectrogram(f=sp.f, t=sp.t[m] - sp.t[m][0], P=sp.P[:, m], W=sp.W[:, m]).save(str(d / "spec.npz"))
        ml = (ld.t >= lo) & (ld.t < hi)
        Loudness(t=ld.t[ml] - ld.t[ml][0], db=ld.db[ml], peaks=ld.peaks[(ld.peaks >= lo) & (ld.peaks < hi)] - lo).save(str(d / "loudness.npz"))
        out.append((d, float(sp.t[m][0]), float(sp.t[m][-1] - sp.t[m][0])))
    return out


def dist(a, b):
    return float(np.hypot((a[0] - b[0]) * 111e3, (a[1] - b[1]) * 111e3 * np.cos(np.deg2rad(b[0]))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", default="data/adsb_20240408_conus_low.parquet")
    ap.add_argument("--data", default="data/eclipse_pilot")
    ap.add_argument("--sites")
    ap.add_argument("--radius-km", type=float, default=5.0)
    ap.add_argument("--tag", default="1h", help="which excerpt (fetch_eclipse_audio.py --tag)")
    ap.add_argument("--parts", type=int, default=2, help="pieces the excerpt is cut into")
    ap.add_argument("--from-part", type=int, help="only search this piece and confirm it on the others (to run pieces in parallel)")
    ap.add_argument("--out", default="results/eclipse_split")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    sites = pd.read_csv("results/eclipse_pilot/sites.csv")
    want = {int(x) for x in a.sites.split(",")} if a.sites else None
    for _, s in sites.iterrows():
        esid, wav = int(s.esid), str(s.daytime_wav)[:-4]
        npz = Path(a.data) / f"ESID_{esid}" / f"{wav}_{a.tag}.npz"
        res_path = f"{a.out}/ESID_{esid:04d}.json" if (a.tag, a.parts, a.from_part) == ("1h", 2, None) else \
            f"{a.out}/ESID_{esid:04d}_{a.tag}_{a.parts}parts_from{a.from_part}.json"
        if (want and esid not in want) or not npz.is_file() or os.path.exists(res_path):
            continue
        t0 = datetime.strptime(wav, "%Y%m%d_%H%M%S").replace(tzinfo=timezone.utc).timestamp()
        work = Path(a.data) / f"ESID_{esid}" / ("split" if (a.tag, a.parts) == ("1h", 2) else f"split_{a.tag}_{a.parts}")
        hv = halves(npz, work, a.parts) if not (work / "ABCDEFGH"[a.parts - 1] / "loudness.npz").exists() else \
            [(work / "ABCDEFGH"[i], *json.load(open(work / "ABCDEFGH"[i] / "piece.json"))) for i in range(a.parts)]
        for d, off, dur in hv:
            json.dump([off, dur], open(d / "piece.json", "w"))
        found = []
        for k, (d, off, dur) in enumerate(hv):  # 1. search each piece (or only --from-part)
            if a.from_part is not None and k != a.from_part:
                found.append(None)
                continue
            ns = SimpleNamespace(spec=str(d / "spec.npz"), loudness=str(d / "loudness.npz"), day=a.day, center=[s.lat, s.lon],
                                 half_km=a.radius_km, t_from=t0 + off - 60, t_to=t0 + off + 60, dur=dur, grid_m=500.0,
                                 out=str(d / "search"))
            with contextlib.redirect_stdout(io.StringIO()):
                r = L.search(ns)
            b = r["best"]
            found.append(dict(lat=b["lat"], lon=b["lon"], clock=b["start"] - (t0 + off), score=b["score"], verdict=r["verdict"],
                              found=b["found"], missed=b["missed"], jets=b["jets"]))
        ok = [f for f in found if f is not None]
        res = dict(site=f"ESID_{esid:04d}", halves=found, between_m=dist((ok[0]["lat"], ok[0]["lon"]), (ok[-1]["lat"], ok[-1]["lon"])),
                   from_reported_m=[dist((f["lat"], f["lon"]), (s.lat, s.lon)) if f else None for f in found], confirm=[])
        pairs = [(i, j) for i in range(a.parts) for j in range(a.parts) if i != j and found[i] is not None]
        for i, j in pairs:  # 2. the place and clock found on piece i, tested on piece j
            f, (d, off, dur) = found[i], hv[j]
            if f["score"] <= 0 or not (f["found"] or not f["jets"].startswith("0.0")):
                res["confirm"].append(dict(skipped="nothing found on the other half"))
                continue
            va = SimpleNamespace(recording=str(d), day=a.day, lat=f["lat"], lon=f["lon"], time=str(t0 + off + f["clock"]),
                                 pos_tol=100.0, time_tol=2.0, elev=None, out=str(d / f"verify_from{i}"))
            with contextlib.redirect_stdout(io.StringIO()):
                v = cli.verify(va)
            res["confirm"].append(dict(src=i, on=j, verdict=v["verdict"], p=v["rank"]["p"], p_time=v["rank"]["p_time"], p_place=v["rank"]["p_place"],
                                       claim=v["rank"]["claim"], best_wrong_time=v["rank"]["best_wrong_time"],
                                       best_wrong_place=v["rank"]["best_wrong_place"], aircraft=cli.aircraft_line(v["aircraft"])))
        json.dump(res, open(res_path, "w"), indent=1, default=float)
        c = ["%s->%s %s p=%.3f" % ("ABCDEFGH"[x["src"]], "ABCDEFGH"[x["on"]], x["verdict"], x["p"]) if "p" in x else "skipped"
             for x in res["confirm"]]
        print(f"{res['site']}: " + "; ".join(f"{'ABCDEFGH'[k]} score {f['score']:.1f} ({len(f['found'])} props, jets {f['jets']}, "
              f"{res['from_reported_m'][k]:.0f} m from reported)" for k, f in enumerate(found) if f) + " | " + ", ".join(c), flush=True)


if __name__ == "__main__":
    main()
