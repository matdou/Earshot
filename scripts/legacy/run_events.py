"""Detect flyby events in a spectrogram and save them. Usage: python scripts/legacy/run_events.py SPEC.npz OUT.json"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from earshot.audio import Spectrogram  # noqa: E402
from earshot.events import detect  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("spec")
    ap.add_argument("out")
    a = ap.parse_args()
    sp = Spectrogram.load(a.spec)
    tic = time.time()
    ev = detect(sp)
    print("time", round(time.time() - tic, 1), "events", len(ev))
    for e in ev:
        print(f"t_cpa {int(e.t_cpa // 60)}:{int(e.t_cpa % 60):02d}  f0 {e.f0:6.1f}  v {e.v:5.1f}  d {e.d:6.0f}  "
              f"str {e.strength:4.2f} rms {e.rms:.4f} n {len(e.t)}  span {e.t.min() / 60:.2f}-{e.t.max() / 60:.2f}")
    json.dump([e.to_dict() for e in ev], open(a.out, "w"))


if __name__ == "__main__":
    main()
