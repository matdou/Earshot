"""Ground elevation from AWS Terrain Tiles (Terrarium PNG, open data), cached on disk.

elevation(lat, lon) -> metres above mean sea level (bilinear within a zoom-12 tile, ~30 m pixels).
Terrarium encoding: h = R * 256 + G + B / 256 - 32768.
Note: this is a terrain model (not a surface model), so buildings and trees are not included.
"""
from __future__ import annotations

import io
import os
import urllib.request

import numpy as np

URL = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
CACHE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "terrain")
ZOOM = 12
_tiles: dict = {}


def _tile_xy(lat, lon, z):
    n = 2 ** z
    x = (lon + 180.0) / 360.0 * n
    y = (1.0 - np.arcsinh(np.tan(np.deg2rad(lat))) / np.pi) / 2.0 * n
    return x, y


def _tile(z, x, y):
    key = (z, x, y)
    if key in _tiles:
        return _tiles[key]
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, f"{z}_{x}_{y}.png")
    if not os.path.exists(path):
        data = urllib.request.urlopen(URL.format(z=z, x=x, y=y), timeout=60).read()
        with open(path, "wb") as f:
            f.write(data)
    from PIL import Image
    a = np.asarray(Image.open(path).convert("RGB"), dtype=np.float64)
    h = a[..., 0] * 256 + a[..., 1] + a[..., 2] / 256 - 32768
    _tiles[key] = h
    return h


def elevation(lat, lon, z=ZOOM):
    """Elevation (m) at arrays or scalars of lat/lon."""
    lat = np.atleast_1d(np.asarray(lat, float))
    lon = np.atleast_1d(np.asarray(lon, float))
    fx, fy = _tile_xy(lat, lon, z)
    out = np.empty(len(lat))
    for i in range(len(lat)):
        tx, ty = int(fx[i]), int(fy[i])
        h = _tile(z, tx, ty)
        px, py = (fx[i] - tx) * 256 - 0.5, (fy[i] - ty) * 256 - 0.5
        x0, y0 = int(np.clip(np.floor(px), 0, 254)), int(np.clip(np.floor(py), 0, 254))
        dx, dy = np.clip(px - x0, 0, 1), np.clip(py - y0, 0, 1)
        out[i] = (h[y0, x0] * (1 - dx) * (1 - dy) + h[y0, x0 + 1] * dx * (1 - dy)
                  + h[y0 + 1, x0] * (1 - dx) * dy + h[y0 + 1, x0 + 1] * dx * dy)
    return out if len(out) > 1 else float(out[0])
