"""Viewer data for the confusion runs of scripts/youtube_nyc_confusion.py (positive run, or negative run: ADS-B +1 h with
the camera at that hour's best point), reusing the tiles and audio of an existing viewer of the same stream and hours.

Usage: python -I scripts/viewer_confusion.py --passes DIR/passes.csv --run true|wrong1|wrong4 --slack 1 \
           --tiles-from VIEWER_DIR --out OUT_DIR [--id 81zxtE82Eik]
Output (never commit it): OUT_DIR/index.html, data.json, data.js; tiles/ and audio/ are symlinked from --tiles-from.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts/archive"), str(ROOT / "scripts"), str(ROOT)]
import viewer_build as V  # noqa: E402
import youtube_eval as Y  # noqa: E402
import youtube_heard as H  # noqa: E402
import youtube_nyc_jets as J  # noqa: E402
import youtube_nyc_shift as S  # noqa: E402
from youtube_nyc_confusion import THR, WRONG_S  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--passes", required=True)
    ap.add_argument("--run", default="true")
    ap.add_argument("--slack", type=int, default=1)
    ap.add_argument("--tiles-from", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--id", default="81zxtE82Eik")
    a = ap.parse_args()
    Y.configure("nyc20")
    Y.load(a.id, audio=False)
    src = json.load(open(Path(a.tiles_from) / "data.json"))
    hours = src["hours"]
    s = a.slack
    P = pd.read_csv(a.passes)
    P = P[(P.run == a.run) & P.hour.isin(hours)].copy()
    P["z_contrast"], P["f0_contrast"], P["shift_contrast"] = P[f"z{s}"], P[f"f0_{s}"], P[f"shift{s}"]
    P["thr_contrast"] = P.cls.map(THR[s]).fillna(THR[s]["other"])
    P["heard_contrast"] = P.z_contrast > P.thr_contrast
    P["t_video_s"] = P.th_video_s
    sh = S.stream_shifts()[a.id]
    off = J.pos_offset("truth")
    O0 = np.array([off[0], off[1], 1.5])
    extra = 0.0 if a.run == "true" else WRONG_S
    flights, hyp = [], {}
    for k in hours:
        Pk = P[P.hour == k]
        dx, dy = (float(Pk.dx.iloc[0]), float(Pk.dy.iloc[0])) if len(Pk) else (0.0, 0.0)
        hyp[k] = dict(dx_m=dx, dy_m=dy, adsb_shift_s=extra)
        rows = Pk.set_index(["hour", "hex"])
        flights += V.build_flights(a.id, [k], O0 + [dx, dy, 0.0], rows,
                                   lambda kk: H.loho_clocks(a.id, kk)["true"] - sh + extra)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for d in ("tiles", "audio"):
        if not (out / d).exists():
            os.symlink(Path(a.tiles_from).resolve() / d, out / d)
    data = {**src, "flights": flights, "run": a.run, "slack_s": s, "hypothesis": hyp}
    (out / "data.json").write_text(json.dumps(data, separators=(",", ":")))
    (out / "data.js").write_text("window.VIEWER_DATA=" + json.dumps(data, separators=(",", ":")) + ";")
    (out / "index.html").write_text((ROOT / "scripts/archive/viewer/index.html").read_text())
    print("wrote", out, len(flights), "flights,", int(sum(f["heard"] for f in flights)), "heard")


if __name__ == "__main__":
    main()
