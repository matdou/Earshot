"""Shared by the scripts: the test regions, the rendered cases' regions, and a cached load of a case's flight tracks."""
import os
import pickle
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from earshot.adsb import flights, load_box  # noqa: E402
from earshot.terrain import elevation  # noqa: E402

REGIONS = {  # name: (lat, lon, ground elevation m)
    "centre_island_ny": (40.90, -73.52, 10),
    "los_angeles": (34.05, -118.25, 90),
    "dallas": (32.78, -96.80, 140),
    "atlanta": (33.75, -84.39, 300),
    "chicago": (41.88, -87.63, 180),
    "denver": (39.74, -104.99, 1600),
    "phoenix": (33.45, -112.07, 340),
    "seattle": (47.61, -122.33, 50),
    "wichita_ks": (37.69, -97.34, 400),
    "ames_ia": (42.03, -93.62, 290),
    # Europe
    "paris": (48.86, 2.35, 50),
    "london": (51.51, -0.13, 20),
    "munich": (48.14, 11.58, 520),
    "madrid": (40.42, -3.70, 650),
    "milan": (45.46, 9.19, 120),
    "amsterdam": (52.37, 4.90, 0),
    "toulouse": (43.60, 1.44, 150),
    "berlin": (52.52, 13.40, 35),
    "limousin_fr": (45.83, 1.26, 300),
    "bavaria_rural_de": (49.30, 11.00, 400),
}

US = ["centre_island_ny", "los_angeles", "dallas", "atlanta", "chicago", "denver", "phoenix", "seattle",
      "wichita_ks", "ames_ia"]


def tracks(case, t, day, lat0, lon0, half, t_from, t_to):
    """The flight tracks of a rendered case (all classes), cached in <case dir>/.cache (gitignored)."""
    path = os.path.join(os.path.dirname(case), ".cache", os.path.basename(case) + f"_tracks_{os.path.basename(day)}.pkl")
    if os.path.exists(path):
        return pickle.load(open(path, "rb"))
    ground = float(elevation(lat0, lon0))
    segs = flights(load_box(day, lat0, lon0, half, t_from - 400, t_to + t["dur"] + 400),
                   lat0, lon0, half, t_from - 400, t_to + t["dur"] + 400, ground_m=ground,
                   keep=("prop", "rotor", "unknown", "jet"))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pickle.dump(segs, open(path, "wb"))
    return segs
