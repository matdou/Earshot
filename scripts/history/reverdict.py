"""Recompute verdicts of saved tbd_search results with the current final_verdict rule.

Usage: python scripts/history/reverdict.py results/e5c/case*/tbd/tbd.json
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from tbd_search import final_verdict  # noqa: E402

for path in sys.argv[1:]:
    r = json.load(open(path))
    label, p, gap, _ = final_verdict(r["all"])
    b = r["best"]
    print(f"{path:50s} {label:12s} p {p:6.3f} gap {gap:5.1f}  err {b.get('err_m', float('nan')):7.0f} m  "
          f"(was {r['verdict']}, p {r['p_value']:.3f})")
