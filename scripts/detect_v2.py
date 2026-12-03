"""Detection table of the contrast detector out to 5 km, for the detection model (one row per pass, with identifiers).

Datasets as scripts/bench_detection.py: all 20 nyc20 streams (clock from found_gt.csv) and the A2O hours at the exact
sensor positions (clocks per recording, leave one hour out). Passes: closest approach within 5 km horizontally, slant
< 5 km, height <= 3 km (earshot.contrast.passes). Per pass: z of the chosen version at the true clock and at 24 wrong
offsets (150-900 s either side), so that thresholds (5 % false alarm per dataset and class) and chance rates can be
computed afterwards.
Output: results/detect_v2/passes.parquet (dataset, unit, hex, registration, type, icao_description, cls, slant_m,
alt_m, speed_ms, th_s, z, z_wrong [24]); no coordinates.
Usage: NUMBA_NUM_THREADS=1 python -I scripts/detect_v2.py [--version v2] [--datasets nyc,a2o] [--procs 4]
"""
import argparse
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import bench_detection as B  # noqa: E402
from earshot import contrast as CT  # noqa: E402
from earshot.adsb import icao_description  # noqa: E402
from earshot import datasets as DS  # noqa: E402
from earshot.nnumber import n_number  # noqa: E402

ROOT = HERE.parent
OUT = ROOT / "results/detect_v2"
NYC_ALL = ["7e7nSJuHBOs", "YmNCtnoFoOw", "WXXWgqXGh80", "oViqSIo9R9I", "HT4K_o6nVmw", "8T09L-yeISc", "HYJZpGmovAg",
           "4gq9INIBzxY", "5kSErhrSFgw", "i5YOT6IThCA", "TymyfwcxH5o", "DL7GYms_1Cw", "81zxtE82Eik", "4x83QGldqrk",
           "499Q1uZbyag", "k-XQXPJuGhY", "dpeogq3Rifs", "BL8YNqKGkt0", "p7W_DvbgolA", "VX7DFuaVy4Q"]


def hour(job):
    ds, unit, version = job
    import warnings
    warnings.simplefilter("ignore", RuntimeWarning)
    sys.path.insert(0, str(HERE))
    if ds == "nyc":
        vid, k = unit.rsplit("_h", 1)
        sp, segs, O, start = DS.nyc(vid, int(k))
    else:
        sp, segs, O, start = DS.a2o(unit)
    rows = []
    for seg, sl, th in CT.passes(segs, O, start, float(sp.t[-1]), close_m=5000.0, slant_max=5000.0, alt_max=3000.0):
        cls = CT.detector_class(seg.type)
        if cls not in B.CLASSES:
            continue
        i = int(np.argmin(np.linalg.norm(seg.xyz - O, axis=1)))
        j0, j1 = max(i - 3, 0), min(i + 3, len(seg.t) - 1)
        spd = float(np.linalg.norm(seg.xyz[j1, :2] - seg.xyz[j0, :2]) / max(seg.t[j1] - seg.t[j0], 1e-3))
        z = B.zs(sp, seg, O, start, cls, version)
        rows.append(dict(dataset=ds, unit=unit, hex=seg.hex, registration=n_number(seg.hex), type=seg.type,
                         icao_description=icao_description(seg.type), cls=cls, slant_m=round(sl), alt_m=round(float(seg.xyz[i, 2] - O[2])),
                         speed_ms=round(spd, 1), th_s=round(th, 1), z=float(z[0]), z_wrong=z[1:].astype(np.float32)))
    print(ds, unit, len(rows), flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="v2")
    ap.add_argument("--datasets", default="nyc,a2o")
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    B.NYC[:] = NYC_ALL  # every nyc20 stream, not only the benchmark's six
    jobs = [(ds, u, a.version) for ds in a.datasets.split(",") for _, u, *_ in B.jobs_for(ds, [a.version])]
    with mp.get_context("fork").Pool(a.procs) as pool:
        rows = sum(pool.map(hour, jobs, chunksize=1), [])
    D = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    D.to_parquet(OUT / f"passes_{a.version}.parquet", index=False)
    print(D.groupby(["dataset", "cls"]).size())


if __name__ == "__main__":
    main()
