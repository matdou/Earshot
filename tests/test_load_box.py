"""earshot.adsb.load_box: the low-memory cut of a day archive gives the same flight segments as load_day."""
import numpy as np
import pandas as pd

from earshot.adsb import flights, load_box, load_day


def test_load_box_gives_the_same_segments_as_load_day(tmp_path):
    rng = np.random.default_rng(0)
    rows = []
    for j in range(40):
        lat0, lon0 = 40.0 + rng.uniform(-1.5, 1.5), -75.0 + rng.uniform(-1.5, 1.5)
        t0 = 1_000_000.0 + rng.uniform(0, 7200)
        n = 300
        t = t0 + np.arange(n) * 1.0
        rows.append(pd.DataFrame(dict(
            hex=f"a{j:05x}", type=rng.choice(["C172", "B738", "R44"]), t=t,
            lat=lat0 + np.arange(n) * rng.uniform(-3e-4, 3e-4), lon=lon0 + np.arange(n) * rng.uniform(-3e-4, 3e-4),
            alt_baro_ft=np.float32(3000.0), alt_geom_ft=np.float32(3100.0), gs_kt=np.float32(100.0),
            track_deg=np.float32(90.0), src="adsb_icao")))
    df = pd.concat(rows, ignore_index=True).sample(frac=1.0, random_state=1).reset_index(drop=True)
    for c in ("hex", "type", "src"):
        df[c] = df[c].astype("category")
    path = str(tmp_path / "day.parquet")
    df.to_parquet(path, row_group_size=2000)  # several row groups, each with its own dictionary
    args = (40.0, -75.0, 30.0, 1_000_000.0, 1_007_200.0)
    a = flights(load_day(path), *args, keep=("prop", "rotor", "unknown", "jet"))
    b = flights(load_box(path, *args), *args, keep=("prop", "rotor", "unknown", "jet"))
    assert len(a) == len(b) > 0
    for x, y in zip(a, b):
        assert x.hex == y.hex and x.type == y.type and np.array_equal(x.t, y.t) and np.array_equal(x.xyz, y.xyz)
