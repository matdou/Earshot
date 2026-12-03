"""Freeze the nyc20 ground-truth clock: the UTC start of every analysed hour of every stream on the ADS-B clock,
as used by the benchmark since v2 (results/youtube_nyc20/clocks.csv), so that earshot.datasets.nyc needs no script.

start_utc = stream start (data/youtube/nyc20/audio/start_times.csv) + k h + loho_s - jet_shift_s + clockscan_s, where
  loho_s       leave-one-hour-out clock of the full-score scan (youtube_heard.loho_clocks, "true")
  jet_shift_s  per-stream jet residual (youtube_nyc_shift.stream_shifts)
  clockscan_s  per-stream zero-offset clock scan (results/youtube_nyc20/found_gt.csv, clockscan_best_s)
Also the stream's start and audio length (for the ADS-B window of the loader). No coordinates.
Usage: python -I scripts/youtube_nyc_clocks.py
"""
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path[:0] = [str(HERE.parent), str(HERE.parents[1])]  # scripts/, repo root
import youtube_eval as Y  # noqa: E402
import youtube_heard as H  # noqa: E402
import youtube_nyc_shift as S  # noqa: E402


def main():
    Y.configure("nyc20")
    G = pd.read_csv(Y.ROOT / "results/youtube_nyc20/found_gt.csv").set_index("id")
    sh = S.stream_shifts()
    rows = []
    for vid in sorted(Y.starts()):
        t_start, _ = Y.starts()[vid]
        audio_s = Y.audio_seconds(vid)
        cs = float(G.loc[vid, "clockscan_best_s"]) if vid in G.index and pd.notna(G.loc[vid, "clockscan_best_s"]) else 0.0
        for k in range(Y.n_hours(vid)):
            lo = H.loho_clocks(vid, k)["true"]
            st = t_start + k * Y.PIECE + lo - sh[vid] + cs
            rows.append(dict(id=vid, hour=k, start_utc=datetime.fromtimestamp(st, timezone.utc).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3] + " UTC",
                             start_unix=round(st, 3), stream_start_unix=t_start, audio_s=round(audio_s, 3), loho_s=lo,
                             jet_shift_s=sh[vid], clockscan_s=cs))
    D = pd.DataFrame(rows)
    D.to_csv(Y.ROOT / "results/youtube_nyc20/clocks.csv", index=False)
    print(D.groupby("id").size().to_string(), len(D))


if __name__ == "__main__":
    main()
