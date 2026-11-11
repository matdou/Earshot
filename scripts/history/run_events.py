"""Detect flyby events in a spectrogram and save them. Usage: python scripts/history/run_events.py SPEC.npz OUT.json"""
import json, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from earshot.audio import Spectrogram  # noqa: E402
from earshot.events import detect  # noqa: E402

sp = Spectrogram.load(sys.argv[1])
tic = time.time()
ev = detect(sp)
print("time", round(time.time() - tic, 1), "events", len(ev))
for e in ev:
    print(f"t_cpa {int(e.t_cpa // 60)}:{int(e.t_cpa % 60):02d}  f0 {e.f0:6.1f}  v {e.v:5.1f}  d {e.d:6.0f}  "
          f"str {e.strength:4.2f} rms {e.rms:.4f} n {len(e.t)}  span {e.t.min() / 60:.2f}-{e.t.max() / 60:.2f}")
json.dump([e.to_dict() for e in ev], open(sys.argv[2], "w"))
