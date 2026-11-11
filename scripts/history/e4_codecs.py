"""E4: do lossy codecs delete faint Doppler tones?

Synthetic propeller flyby (fundamental + 3 harmonics, exact Doppler) mixed into real outdoor
background (AeroSonicDB no-aircraft clips) at controlled SNR, encoded with typical codecs via
ffmpeg, decoded, and tracked. Reports ridge recovery (fraction of frames within 0.5% of truth)
and log-frequency error.
"""
import glob
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import soundfile as sf

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from earshot import ridges as R  # noqa: E402
from earshot.physics import predict_log_freq, straight_track  # noqa: E402

FS = 22050
CODECS = {
    "wav": None,
    "mp3_128k": ["-c:a", "libmp3lame", "-b:a", "128k"],
    "mp3_64k": ["-c:a", "libmp3lame", "-b:a", "64k"],
    "aac_128k": ["-c:a", "aac", "-b:a", "128k"],
    "aac_64k": ["-c:a", "aac", "-b:a", "64k"],
    "opus_96k": ["-c:a", "libopus", "-b:a", "96k"],
    "opus_24k_voip": ["-c:a", "libopus", "-b:a", "24k", "-application", "voip"],
}


def background(n_clips=4, seed=0):
    fs_ = sorted(glob.glob("data/aerosonicdb/audio/0/*_0_0.wav"))
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(fs_), n_clips, replace=False)
    x = np.concatenate([sf.read(fs_[i])[0] for i in pick])
    return x


def flyby_audio(dur, f0, snr_db, bg, rng, h=600, off=400, v=55):
    te, S = straight_track(v, h, off, dur + 60)
    t = np.arange(int(dur * FS)) / FS - dur / 2
    lr = predict_log_freq(S, te, np.zeros(3), t)[0]
    lr = np.nan_to_num(lr)
    inst = f0 * np.exp(lr)
    ph = 2 * np.pi * np.cumsum(inst) / FS
    rng_m = np.linalg.norm(S - 0, axis=1)
    amp_r = np.interp(t, te + rng_m / 343.0, 1.0 / np.maximum(rng_m, 1.0))
    amp_r /= amp_r.max()
    tone = sum(a * np.sin(n * ph + rng.uniform(0, 6.28)) for n, a in zip([1, 2, 3, 4], [1.0, 0.6, 0.4, 0.25]))
    tone *= amp_r
    b = bg[: len(tone)]
    # SNR defined at closest approach, tone power vs background power in a 1 Hz-wide band at f0
    f, Pb = __import__("scipy.signal", fromlist=["welch"]).welch(b, FS, nperseg=FS)
    pb_band = np.interp(f0, f, Pb)  # per Hz
    p_tone = 0.5  # fundamental power at peak
    g = np.sqrt(pb_band * 10 ** (snr_db / 10) / p_tone)
    return g * tone + b, t, f0 * np.exp(lr)


def codec_roundtrip(x, args):
    if args is None:
        return x
    with tempfile.TemporaryDirectory() as d:
        sf.write(f"{d}/in.wav", x / max(1e-9, np.abs(x).max()) * 0.9, FS)
        ext = "mp3" if "libmp3lame" in args else ("m4a" if "aac" in args else "ogg")
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", f"{d}/in.wav", *args, f"{d}/o.{ext}"], check=True)
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", f"{d}/o.{ext}", "-ar", str(FS), "-ac", "1", f"{d}/out.wav"], check=True)
        y, _ = sf.read(f"{d}/out.wav")
    n = min(len(y), len(x))
    return y[:n]


def track(y, harmonics):
    f, t, P = R.spectrogram(y, FS)
    W = R.whiten(P)
    lf, L = R.to_logf(f, W, 40, 2000, 96)
    G = R.harmonic_stack(lf, L, harmonics, 96) if len(harmonics) > 1 else np.log(np.maximum(L, 1e-3))
    path, _ = R.viterbi_ridge(G, 3)
    return t, R.refine_peak(lf, L, path)


def main():
    bg = background(8)
    rng = np.random.default_rng(1)
    dur = 60.0
    res = []
    for snr in [-10, -5, 0, 5, 10]:
        for f0 in [85.0, 140.0]:
            for rep in range(2):
                x, t_audio, ftrue = flyby_audio(dur, f0, snr, bg[rep * FS * 5:], rng)
                for name, args in CODECS.items():
                    y = codec_roundtrip(x, args)
                    for hs in [(1,), (1, 2, 3, 4)]:
                        tt, ly = track(y, hs)
                        lt = np.log(np.interp(tt - dur / 2, t_audio, ftrue))
                        e = ly - lt
                        ok = np.abs(e) < 0.005
                        res.append(dict(snr=snr, f0=f0, rep=rep, codec=name, stack=len(hs) > 1,
                                        recovered=float(ok.mean()), err_med=float(np.median(np.abs(e[ok]))) if ok.any() else np.nan))
    os.makedirs("results", exist_ok=True)
    json.dump(res, open("results/e4_codecs.json", "w"), indent=1)
    import pandas as pd
    df = pd.DataFrame(res)
    tab = df.groupby(["codec", "stack", "snr"]).recovered.mean().unstack("snr")
    print("fraction of frames tracked within 0.5% of the true frequency (60 s flyby, background = real suburban audio)")
    print(tab.round(2).to_string())
    print()
    print("median |log f error| on tracked frames, all SNRs")
    print(df.groupby(["codec", "stack"]).err_med.median().unstack("stack").to_string())


if __name__ == "__main__":
    main()
