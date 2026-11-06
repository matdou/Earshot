"""Forward model: received frequency of a moving tonal source at a fixed microphone.

Exact retarded time with uniform wind, valid for any trajectory (turns, climbs).
The received frequency is f0(t_e) * dt_e/dt_r, so no constant-velocity approximation is used.

Units: metres, seconds, Hz. Positions in a local east-north-up frame.
"""
from __future__ import annotations

import numpy as np

C0 = 343.0  # m/s at 20 C


def sound_speed(temp_c: float) -> float:
    return 331.3 * np.sqrt(1.0 + temp_c / 273.15)


def travel_time(D: np.ndarray, c: float, W: np.ndarray | None = None) -> np.ndarray:
    """Propagation time for separation vectors D = O - S(t_e), shape (..., 3), uniform wind W.

    Solves |D - W tau| = c tau in closed form.
    """
    if W is None or not np.any(W):
        return np.linalg.norm(D, axis=-1) / c
    W = np.asarray(W, float)
    dw = D @ W
    w2 = W @ W
    a = c * c - w2
    return (-dw + np.sqrt(dw * dw + a * (D * D).sum(-1))) / a


def received_log_ratio(S: np.ndarray, te: np.ndarray, O: np.ndarray, c: float = C0,
                       W: np.ndarray | None = None):
    """For a source sampled at emission times te (positions S, shape (n, 3)) and microphones O
    (shape (m, 3) or (3,)), return reception times tr (m, n) and log(dt_e/dt_r) (m, n).

    log f_obs(tr) = log f0(te) + log_ratio.
    """
    O = np.atleast_2d(O)
    D = O[:, None, :] - S[None, :, :]
    tau = travel_time(D, c, W)
    tr = te[None, :] + tau
    # derivative by central differences on the emission grid
    dtr = np.gradient(tr, te, axis=1)
    return tr, -np.log(dtr)


def predict_log_freq(S, te, O, t_query, c=C0, W=None):
    """log(f_obs/f0) at reception times t_query (m, k) or (k,), NaN outside the covered span."""
    tr, lr = received_log_ratio(S, te, O, c, W)
    t_query = np.broadcast_to(t_query, (tr.shape[0],) + np.shape(t_query)[-1:])
    out = np.empty(t_query.shape)
    for i in range(tr.shape[0]):
        out[i] = np.interp(t_query[i], tr[i], lr[i], left=np.nan, right=np.nan)
    return out


def straight_track(v: float, h: float, offset: float, duration: float, dt: float = 0.25,
                   heading_deg: float = 90.0, climb: float = 0.0, turn_rate_deg: float = 0.0):
    """Synthetic trajectory passing the origin's vicinity: closest horizontal approach `offset`
    at t=0, altitude h, speed v. Optional climb rate (m/s) and constant turn rate."""
    te = np.arange(-duration / 2, duration / 2 + dt, dt)
    hd = np.deg2rad(heading_deg) + np.deg2rad(turn_rate_deg) * te
    if turn_rate_deg == 0.0:
        along = v * te
        x = along * np.sin(hd)
        y = along * np.cos(hd)
    else:
        # integrate heading
        vx = v * np.sin(hd)
        vy = v * np.cos(hd)
        x = np.cumsum(vx) * dt
        y = np.cumsum(vy) * dt
        i0 = len(te) // 2
        x -= x[i0]
        y -= y[i0]
    h0 = np.deg2rad(heading_deg)
    # perpendicular offset (to the right of the heading)
    x = x + offset * np.cos(h0)
    y = y - offset * np.sin(h0)
    z = h + climb * te
    return te, np.stack([x, y, z], 1)


def enu_from_latlon(lat, lon, alt_m, lat0, lon0):
    """Small-area equirectangular projection, adequate within ~300 km for this purpose."""
    R = 6371000.0
    x = np.deg2rad(lon - lon0) * R * np.cos(np.deg2rad(lat0))
    y = np.deg2rad(lat - lat0) * R
    return np.stack([x, y, alt_m], -1)
