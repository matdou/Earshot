"""Local-contrast tonal test: is a flight's predicted Doppler line brighter than the spectrum right next to it?

Per pass (aircraft track `seg`, microphone O, recording start): the predicted Doppler ratio r(t) on the frames of the
class's window. Per f0 candidate and clock slack s: on = log power along h * f0 * r(t + s) (nearest bin, harmonics
h = 1..nh), off = mean log power at the same frames in the bands +-[d/2, d] around each harmonic, d = min(60 Hz,
0.45 f0) (never reaching the next harmonic). Per-frame contrast c = mean over harmonics of (on - off); statistic per
(f0, s) = mean(c) / sd(c) * sqrt(n frames); z = max over (f0, s).

Unlike the legacy test (earshot.locate.flight_zs: brightness at O against the same flight seen from 8 positions
1.5 km away, z > Z_FOUND), this z is a local contrast in the spectrogram: it does not change scale with the ring and
has no fixed threshold. It is thresholded per recording and class at wrong moments (5 % false alarm; see
threshold), so the likelihood terms of earshot.evidence (p_prop / p_chance, fitted on the ring z > 4) do not apply;
`llr` uses the false-alarm rate of the threshold and the per-class detection rates measured on the nyc20 batch.

VERSION "v2.1" (default since 2026-12-04) = v2 with one clock per recording for every class (no prop slack) and
rotors judged within +-60 degrees of closest approach (window "angle"): sharper in position for the same detection
(scripts/ring_test.py; see SETTINGS_V21).
Per-class settings, VERSION "v2" ( docs/ablation_offset.md, docs/lab_notebook.md "Jets", results/bench/):
no per-aircraft clock slack (one clock per recording) except propellers (unchanged from v1, +-4 s: small
aircraft's ADS-B timing varies from one aircraft to the next, results/bench/); jets: frames within +-6 s of closest approach, 8 Hz (2 bins)
Gaussian blur of the log spectrogram over frequency, one line, f0 300-3800 Hz; props: distance window (frames with
slant < max(1500 m, 2 x CPA slant)), blade pass (earshot.adsb.blade_pass_range) +-15 %, 6 harmonics (unknown type:
40-300 Hz), the line required on both sides of closest approach (z >= 2 before and after, at the best f0; rejects
matches of a steady line on the flat part of a far pass); rotors: fixed +-40 s window around closest approach, 60-800 Hz, 6 harmonics; others: distance window,
60-800 Hz, 3 harmonics. VERSION "v1" (nyc20 ablation, scripts/youtube_nyc_ablation.py) keeps the earlier settings:
slack -4..+4 s for all classes, jets on the distance window, 300-2000 Hz, no blur, rotors 3 harmonics.
"""
from __future__ import annotations

import numpy as np
from numba import njit
from scipy import signal

from .adsb import _load_icao_table, blade_pass_range, engine_class
from .numba_grid import numba_closest_point
from .score import predict_curve
from .traffic import Segment

C = 346.0
FS, NPER, HOP = 8000, 2048, 1024
STEP = 1.02  # f0 grid: 2 % log steps
SLACK = np.arange(-4.0, 4.0 + 1e-6, 0.5)
FIX_W = 40.0
# window: "distance" | "fixed" (+-FIX_W) | "cpa" (+-half s) | "angle" (frames within +-half degrees of closest
# approach, seen from the microphone: slant <= CPA slant / cos(half)); slack: clock shifts searched (s); blur: Gaussian sigma in
# frequency bins; f0: (lo, hi) Hz or "blade" (blade pass range of the type); nh: harmonics
SETTINGS_V1 = {
    "jet": dict(window="distance", slack=SLACK, blur=0, f0=(300.0, 2000.0), nh=1),
    "prop": dict(window="distance", slack=SLACK, blur=0, f0="blade", nh=6),
    "rotor": dict(window="fixed", slack=SLACK, blur=0, f0=(60.0, 800.0), nh=3),
    "other": dict(window="distance", slack=SLACK, blur=0, f0=(60.0, 800.0), nh=3),
}
NO_SLACK = np.array([0.0])
SETTINGS_V2 = {
    "jet": dict(window="cpa", half=6.0, slack=NO_SLACK, blur=2, f0=(300.0, 3800.0), nh=1),
    "prop": dict(window="distance", slack=SLACK, blur=0, f0="blade", nh=6, halves=2.0),
    "rotor": dict(window="fixed", slack=NO_SLACK, blur=0, f0=(60.0, 800.0), nh=6),
    "other": dict(window="distance", slack=NO_SLACK, blur=0, f0=(60.0, 800.0), nh=3),
}
# v2.1 (2026-12-04, scripts/ring_test.py, results/bench/ring_test_nyc.json; 1289 close passes, 58 nyc streams): one
# clock per recording for every class (prop slack +-4 s let a pass shift in time = slide along its track: share of
# points 500 m away still hearing a heard prop pass 65 % -> 46 %, detection 74.5 % -> 71.3 %); rotors judged within
# +-60 degrees of closest approach instead of a fixed +-40 s (500 m: 49 % -> 38 %, detection 76.7 % -> 76.0 %).
SETTINGS_V21 = {**SETTINGS_V2, "prop": {**SETTINGS_V2["prop"], "slack": NO_SLACK},
                "rotor": {**SETTINGS_V2["rotor"], "window": "angle", "half": 60.0}}
# v3 candidate: v2 + Doppler-slope requirement (the predicted curve must beat a constant-frequency line on the same
# frames by SLOPE_MIN in z, else the pass is not heard): rejects flat-looking matches of far passes on steady lines
SLOPE_MIN = 1.0
SETTINGS_V3 = {k: {**v, "slope": SLOPE_MIN} for k, v in SETTINGS_V2.items()}
VERSIONS = {"v1": SETTINGS_V1, "v2": SETTINGS_V2, "v2.1": SETTINGS_V21, "v3": SETTINGS_V3}
VERSION = "v2.1"
SETTINGS = SETTINGS_V21


def use(version):
    """Switch the per-class settings (v1 | v2 | v2.1 | v3) for the whole module."""
    global VERSION, SETTINGS
    VERSION, SETTINGS = version, VERSIONS[version]
FALSE_ALARM = 0.05
ENGINE = "numba"  # "numba" | "numpy" (reference)
# P(z > per-recording threshold | true place and clock), close (< 1.5 km) low (<= 1.5 km) passes, 6 nyc20 streams
# (58 hours): version v2.1 (scripts/ring_test.py: jet 45.5 % of 908, prop 71.3 % of 94, rotor 76.0 % of 287); v2 had
# jet 43.0 %, prop 70.2 %, rotor 73.5 % (scripts/bench_detection.py, results/bench/detection_v1_v2_jet_prop_rotor.json)
P_DET = {"rotor": 0.76, "prop": 0.71, "jet": 0.455, "other": 0.3}


def detector_class(typ):
    """rotor / prop / jet / other from the ICAO type (Doc 8643 description, else earshot.adsb.engine_class)."""
    rec = _load_icao_table().get((typ or "").strip().upper())
    k = f"{rec[2]}{rec[1]}{rec[0]}" if rec else ""
    if k[:1] in ("H", "G") or engine_class(typ) == "rotor":
        return "rotor"
    if engine_class(typ) == "jet" or k[-1:] == "J":
        return "jet"
    if k[:1] in ("L", "A") and k[-1:] in ("P", "T"):
        return "prop"
    return "other"


def grid(lo, hi):
    return lo * STEP ** np.arange(int(np.log(hi / lo) / np.log(STEP)) + 1)


def f0_grid(cls, typ):
    """(f0 candidates, number of harmonics) of a class under the current SETTINGS."""
    st = SETTINGS.get(cls, SETTINGS["other"])
    if st["f0"] == "blade":
        b = blade_pass_range(typ)
        return (grid(b[0] / 1.15, b[1] * 1.15) if b else grid(40.0, 300.0)), st["nh"]
    return grid(*st["f0"]), st["nh"]


class Spec:
    """Log spectrogram for the contrast test (8 kHz audio, 2048 / 1024: 3.9 Hz bins, 0.128 s hop, per-bin median
    removed) with a cumulative sum over frequency for the off bands."""

    def __init__(self, x, fs=FS):
        f, t, Z = signal.spectrogram(np.asarray(x, float), fs, nperseg=NPER, noverlap=NPER - HOP)
        P = np.log(Z.T.astype(np.float32) + 1e-14)
        P -= np.median(P, 0, keepdims=True)
        self.t, self.f, self.df, self.P = t, f, f[1] - f[0], P
        self.C = np.concatenate([np.zeros((len(t), 1), np.float32), np.cumsum(P, 1, dtype=np.float32)], 1)
        self.nf = P.shape[1]
        self._blur = {0: self}

    @classmethod
    def from_arrays(cls, t, f, P):
        """A Spec from a stored spectrogram (log power with the per-bin median removed, frames x bins)."""
        b = object.__new__(cls)
        b.t, b.f, b.df, b.P = t, f, f[1] - f[0], np.asarray(P, np.float32)
        b.C = np.concatenate([np.zeros((len(t), 1), np.float32), np.cumsum(b.P, 1, dtype=np.float32)], 1)
        b.nf = b.P.shape[1]
        b._blur = {0: b}
        return b

    def blurred(self, sigma):
        """The same spectrogram with a Gaussian blur of `sigma` bins over frequency (cached)."""
        if sigma not in self._blur:
            from scipy.ndimage import gaussian_filter1d
            b = object.__new__(Spec)
            b.t, b.f, b.df, b.nf = self.t, self.f, self.df, self.nf
            b.P = gaussian_filter1d(self.P, sigma, axis=1).astype(np.float32)
            b.C = np.concatenate([np.zeros((len(b.t), 1), np.float32), np.cumsum(b.P, 1, dtype=np.float32)], 1)
            b._blur = {0: b}
            self._blur[sigma] = b
        return self._blur[sigma]


def trim(seg, O, half=600.0):
    k, _ = numba_closest_point(seg.xyz, float(O[0]), float(O[1]), float(O[2]))
    m = np.abs(seg.t - seg.t[k]) <= half
    return Segment(seg.hex, seg.type, seg.t[m], seg.xyz[m], seg.src, seg.source)


def _window(sp, seg, O, start, window, half=None):
    """Recording times and Doppler ratios of the frames tested, or None. window "cpa": frames within +-half s of
    closest approach (heard time)."""
    tseg = trim(seg, O)
    if len(tseg.t) < 3:
        return None
    a, b = tseg.t[0] - start, tseg.t[-1] - start
    pad = 45.0 if window in ("fixed", "cpa") else 0.0
    tw = sp.t[(sp.t > a - 5 - pad) & (sp.t < b + 15 + pad)]
    if len(tw) < 8:
        return None
    lr, rng = predict_curve(tseg, O, start, tw, c=C)
    ok = np.isfinite(lr) & np.isfinite(rng)
    if ok.sum() < 8:
        return None
    if window == "angle":
        ok &= rng <= float(np.nanmin(rng[ok])) / np.cos(np.radians(half))
    elif window in ("fixed", "cpa"):
        tc = tw[ok][int(np.argmin(rng[ok]))]
        ok &= np.abs(tw - tc) <= (FIX_W if window == "fixed" else half)
    else:
        lim = max(1500.0, 2 * float(np.nanmin(rng[ok])))
        ok &= (rng < lim) & (tw > a - 5) & (tw < b + 15)
    if ok.sum() < 8:
        return None
    return tw[ok], np.exp(lr[ok])


CLASSES = ("jet", "prop", "rotor")  # the classes the contrast test is run on
WRONG = np.r_[np.linspace(150, 900, 12), -np.linspace(150, 900, 12)]  # wrong clock offsets (s) giving the chance level
FAR = dict(close_m=5000.0, slant_max=5000.0, alt_max=3000.0)  # passes(): every low pass within 5 km, not only close ones


def z_at(sp, seg, O, start, cls, offsets, rules=True):
    """z of one pass at each clock offset (s; the audio is heard at start + offset), under the current SETTINGS of cls.
    rules=True: the class's own clock slack around each offset and its halves / slope rules (NaN when no window, -inf
    when a rule fails: tested, not heard); rules=False: plain z at exactly these offsets (None when no window)."""
    st = SETTINGS[cls]
    offsets = np.asarray(offsets, float)
    w = _window(sp, seg, O, start, st["window"], st.get("half"))
    if w is None:
        return np.full(len(offsets), np.nan) if rules else None
    s = sp.blurred(st["blur"]) if st.get("blur") else sp
    F0, nh = f0_grid(cls, seg.type)
    sl = np.asarray(st["slack"], float) if rules else np.zeros(1)
    shifts = (offsets[:, None] + sl[None, :]).ravel()
    Z = np.asarray(contrast_z_numba(s, w[0], w[1], F0, nh, -shifts), float)  # slack s = clock -s
    with np.errstate(all="ignore"):
        zz = np.nanmax(np.where(np.isfinite(Z), Z, -np.inf), 1).reshape(len(offsets), len(sl)).max(1)
        if not rules:
            return zz
        if st.get("halves") is not None:  # the line must be there before AND after closest approach
            tc = w[0][int(np.argmax(np.abs(np.gradient(w[1]))))]  # fastest Doppler change = closest approach
            ib = np.argmax(np.where(np.isfinite(Z), Z, -np.inf), 1)  # best f0 per shift
            ok = np.ones(len(shifts), bool)
            for m in (w[0] < tc, w[0] >= tc):
                if m.sum() < 8:
                    ok[:] = False
                    break
                Zh = np.asarray(contrast_z_numba(s, w[0][m], w[1][m], F0, nh, -shifts), float)
                ok &= Zh[np.arange(len(shifts)), ib] >= st["halves"]
            zz = np.where(ok.reshape(len(offsets), len(sl)).any(1), zz, -np.inf)
        if st.get("slope") is not None:  # the curve must beat a constant-frequency line at the same offset
            Zf = np.asarray(contrast_z_numba(s, w[0], np.full_like(w[1], np.median(w[1])), F0, nh, -shifts), float)
            zf = np.nanmax(np.where(np.isfinite(Zf), Zf, -np.inf), 1).reshape(len(offsets), len(sl)).max(1)
            zz = np.where(zz - zf >= st["slope"], zz, -np.inf)
    zz[np.isnan(zz) | (zz == np.inf)] = np.nan  # -inf (slope rule failed) stays: tested, not heard
    return zz


def contrast(sp, seg, O, start, cls=None, window=None, slack=None):
    """(z, f0, shift) of the local-contrast test of one pass; NaN if fewer than 8 usable frames. `cls` picks the
    f0 grid and the defaults of `window` and `slack` (SETTINGS)."""
    cls = detector_class(seg.type) if cls is None else cls
    st = SETTINGS.get(cls, SETTINGS["other"])
    window = st["window"] if window is None else window
    slack = st["slack"] if slack is None else np.atleast_1d(np.asarray(slack, float))
    nan = (np.nan, np.nan, np.nan)
    w = _window(sp, seg, np.asarray(O, float), start, window, st.get("half"))
    sp = sp.blurred(st["blur"]) if st.get("blur") else sp
    if w is None:
        return nan
    tw, r = w
    F0, nh = f0_grid(cls, seg.type)
    zfun = contrast_z_numba if ENGINE == "numba" else contrast_z_numpy
    Z = zfun(sp, tw, r, F0, nh, np.asarray(slack, float))
    if st.get("halves") is not None:  # the line must be there before AND after closest approach
        Z = np.asarray(Z, float)
        tc = tw[int(np.argmax(np.abs(np.gradient(r))))]  # fastest Doppler change = closest approach
        ib = np.argmax(np.where(np.isfinite(Z), Z, -np.inf), 1)
        ok = np.ones(len(slack), bool)
        for m in (tw < tc, tw >= tc):
            if m.sum() < 8:
                ok[:] = False
                break
            Zh = np.asarray(zfun(sp, tw[m], r[m], F0, nh, np.asarray(slack, float)), float)
            ok &= Zh[np.arange(len(slack)), ib] >= st["halves"]
        Z = np.where(ok[:, None], Z, np.nan)
    if st.get("slope") is not None:
        Zf = zfun(sp, tw, np.full_like(r, np.median(r)), F0, nh, np.asarray(slack, float))
        Z = np.where(Z - np.nanmax(Zf) >= st["slope"], Z, np.nan)
    if not np.isfinite(Z).any():
        return nan
    i, j = np.unravel_index(int(np.nanargmax(Z)), Z.shape)
    return float(Z[i, j]), float(F0[j]), float(slack[i])


def contrast_z_numpy(sp, tw, r, F0, nh, slack):
    """Reference implementation: z per (shift, f0), NaN where fewer than max(8, 0.6 x frames) frames are usable."""
    dt = sp.t[1] - sp.t[0]
    hh = np.arange(1, nh + 1)
    d = np.minimum(60.0, 0.45 * F0)[:, None, None]
    out = np.full((len(slack), len(F0)), np.nan)
    for k, s in enumerate(slack):
        ti = np.rint((tw + s - sp.t[0]) / dt).astype(int)
        m = (ti >= 0) & (ti < len(sp.t))
        if m.sum() < 8:
            continue
        ti_, r_ = ti[m], r[m]
        fb = F0[:, None, None] * hh[None, :, None] * r_[None, None, :] / sp.df  # G x H x T, in bins
        lo1, lo2 = np.rint(fb - d / sp.df).astype(int), np.rint(fb - d / 2 / sp.df).astype(int)
        hi1, hi2 = np.rint(fb + d / 2 / sp.df).astype(int), np.rint(fb + d / sp.df).astype(int)
        valid = (lo1 >= 1) & (hi2 < sp.nf - 1)
        fi = np.clip(np.rint(fb).astype(int), 0, sp.nf - 1)
        lo1, lo2, hi1, hi2 = (np.clip(a, 0, sp.nf - 1) for a in (lo1, lo2, hi1, hi2))
        T = ti_[None, None, :]
        on = sp.P[T, fi]
        offs = (sp.C[T, lo2 + 1] - sp.C[T, lo1] + sp.C[T, hi2 + 1] - sp.C[T, hi1]) / np.maximum(lo2 - lo1 + hi2 - hi1 + 2, 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            cf = np.nanmean(np.where(valid, on - offs, np.nan), 1)  # G x T (mean over harmonics)
            n = np.isfinite(cf).sum(1)
            z = np.nanmean(cf, 1) / np.maximum(np.nanstd(cf, 1), 1e-3) * np.sqrt(n)
        z[n < max(8, 0.6 * len(ti_))] = np.nan
        out[k] = z
    return out


@njit(nogil=True, cache=True)
def numba_contrast_z(P, Ccum, sp_t0, dt, df, tw, r, F0, nh, slack):
    """Kernel of contrast_z_numpy: on / off-band means along h * f0 * r(t + s), z per (shift, f0). The bins of each
    (frame, f0, harmonic) depend on r(t) only, so they are computed once and reused for every shift; frames that fall
    outside the spectrogram at a shift are dropped (with their own r). Loops run frame-outer so that one spectrogram
    row stays in cache over all f0 candidates; sd from the running sums of c and c^2."""
    nt, nf = P.shape
    S, G, T = len(slack), len(F0), len(tw)
    out = np.full((S, G), np.nan)
    FI = np.empty((T, G, nh), np.int32)  # fi, or -1 where the off bands leave the spectrum
    L1 = np.empty((T, G, nh), np.int32)
    L2 = np.empty((T, G, nh), np.int32)  # lo2 + 1
    H1 = np.empty((T, G, nh), np.int32)
    H2 = np.empty((T, G, nh), np.int32)  # hi2 + 1
    WD = np.empty((T, G, nh), np.float32)
    for t in range(T):
        for g in range(G):
            d = min(60.0, 0.45 * F0[g])
            for h in range(nh):
                fb = F0[g] * (h + 1) * r[t] / df
                lo1 = np.int64(np.rint(fb - d / df))
                lo2 = np.int64(np.rint(fb - d / 2 / df))
                hi1 = np.int64(np.rint(fb + d / 2 / df))
                hi2 = np.int64(np.rint(fb + d / df))
                if lo1 < 1 or hi2 >= nf - 1:
                    FI[t, g, h] = -1
                    continue
                FI[t, g, h] = min(max(np.int64(np.rint(fb)), 0), nf - 1)
                L1[t, g, h] = lo1
                L2[t, g, h] = lo2 + 1
                H1[t, g, h] = hi1
                H2[t, g, h] = hi2 + 1
                WD[t, g, h] = max(lo2 - lo1 + hi2 - hi1 + 2, 1)
    s1 = np.empty(G)
    s2 = np.empty(G)
    nn = np.empty(G, np.int64)
    for k in range(S):
        s1[:] = 0.0
        s2[:] = 0.0
        nn[:] = 0
        nin = 0
        for t in range(T):
            i = np.int64(np.rint((tw[t] + slack[k] - sp_t0) / dt))
            if i < 0 or i >= nt:
                continue
            nin += 1
            for g in range(G):
                acc = 0.0
                nv = 0
                for h in range(nh):
                    fi = FI[t, g, h]
                    if fi < 0:
                        continue
                    off = (Ccum[i, L2[t, g, h]] - Ccum[i, L1[t, g, h]] + Ccum[i, H2[t, g, h]] - Ccum[i, H1[t, g, h]]) / WD[t, g, h]
                    acc += P[i, fi] - off
                    nv += 1
                if nv > 0:
                    c = acc / nv
                    s1[g] += c
                    s2[g] += c * c
                    nn[g] += 1
        if nin < 8:
            continue
        nmin = max(8.0, 0.6 * nin)
        for g in range(G):
            n = nn[g]
            if n < nmin or n == 0:
                continue
            mu = s1[g] / n
            var = max(s2[g] / n - mu * mu, 0.0)
            out[k, g] = mu / max(np.sqrt(var), 1e-3) * np.sqrt(n)
    return out


def contrast_z_numba(sp, tw, r, F0, nh, slack):
    return numba_contrast_z(sp.P, sp.C, float(sp.t[0]), float(sp.t[1] - sp.t[0]), float(sp.df), np.asarray(tw, float),
                            np.asarray(r, float), np.asarray(F0, float), int(nh), np.asarray(slack, float))


def threshold(z_wrong, q=100 * (1 - FALSE_ALARM)):
    """Per-recording, per-class threshold: the (1 - FALSE_ALARM) quantile of z at wrong moments."""
    z = np.asarray(z_wrong, float)
    z = z[np.isfinite(z)]
    return float(np.percentile(z, q)) if len(z) else np.inf


def llr(heard, cls, p_fa=FALSE_ALARM):
    """Log likelihood ratio of one test (heard or not) for the right place and time against unrelated audio."""
    p = P_DET.get(cls, P_DET["other"])
    return np.where(heard, np.log(p / p_fa), np.log((1 - p) / (1 - p_fa)))


def passes(segs, O, start, dur, close_m=3000.0, slant_max=1500.0, alt_max=1500.0, edge=10.0):
    """Closest piece per aircraft with closest approach within close_m of O, heard inside the recording, slant <
    slant_max and height <= alt_max: (seg, slant, heard time)."""
    best = {}
    for seg in segs:
        h = np.hypot(*(seg.xyz[:, :2] - O[:2]).T)
        i = int(np.argmin(h))
        if h[i] > close_m:
            continue
        sl = float(np.hypot(h[i], seg.xyz[i, 2] - O[2]))
        th = float(seg.t[i] + sl / C - start)
        if not (edge <= th <= dur - edge) or sl >= slant_max or seg.xyz[i, 2] > alt_max:
            continue
        if seg.hex not in best or h[i] < best[seg.hex][3]:
            best[seg.hex] = (seg, sl, th, float(h[i]))
    return [v[:3] for v in best.values()]


def tests(sp, segs, O, start):
    """Contrast test of every close low pass at (O, start): list of dict(cls, z, f0, shift, slant, th, seg)."""
    O = np.asarray(O, float)
    out = []
    for seg, sl, th in passes(segs, O, start, float(sp.t[-1])):
        cls = detector_class(seg.type)
        z, f0, s = contrast(sp, seg, O, start, cls)
        out.append(dict(cls=cls, z=z, f0=f0, shift=s, slant=sl, th=th, seg=seg))
    return out


def score(tested, thr):
    """Sum of llr over tests; thr: {cls: threshold} of this recording."""
    if not tested:
        return 0.0
    heard = np.array([np.isfinite(e["z"]) and e["z"] > thr.get(e["cls"], np.inf) for e in tested])
    return float(sum(float(llr(h, e["cls"])) for h, e in zip(heard, tested)))
