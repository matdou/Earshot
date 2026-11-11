"""Compare engine_class (v6.2 heuristic) vs engine_class_8643 (ICAO Doc 8643 table).

Evaluates all aircraft types and flights across the three ADS-B days:
  - 2025-07-15
  - 2025-07-12
  - 2025-01-15
Writes results/icao_types/diff.csv and prints the top changes.

Usage: python scripts/icao_types_diff.py [--out results/icao_types/diff.csv]
"""
import argparse
import csv
import os
import sys
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from earshot.adsb import engine_class, engine_class_8643, _load_icao_table  # noqa: E402

DAYS = [
    ("2025-07-15", ROOT / "data/adsb_20250715_conus_low.parquet"),
    ("2025-07-12", ROOT / "data/adsb_20250712_conus_low.parquet"),
    ("2025-01-15", ROOT / "data/adsb_20250115_conus_low.parquet"),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(ROOT / "results/icao_types/diff.csv"), help="Output CSV path")
    args = ap.parse_args()

    table = _load_icao_table()
    flight_counts = Counter()
    point_counts = Counter()
    total_flights = 0
    total_points = 0

    for day_str, path in DAYS:
        if not path.exists():
            print(f"Warning: {path} not found, skipping {day_str}", file=sys.stderr)
            continue
        t = pq.read_table(str(path), columns=["hex", "type"])
        df = t.to_pandas()
        total_points += len(df)
        pt_c = df["type"].fillna("").value_counts()
        for typ, cnt in pt_c.items():
            point_counts[typ] += cnt

        fl_df = df.drop_duplicates(subset=["hex", "type"])
        total_flights += len(fl_df)
        fl_c = fl_df["type"].fillna("").value_counts()
        for typ, cnt in fl_c.items():
            flight_counts[typ] += cnt

    diff_rows = []
    all_types = set(flight_counts.keys())
    n_changed_types = 0
    n_changed_flights = 0
    n_changed_points = 0

    for typ in sorted(all_types):
        c_old = engine_class(typ)
        c_new = engine_class_8643(typ)
        if c_old != c_new:
            n_changed_types += 1
            n_changed_flights += flight_counts[typ]
            n_changed_points += point_counts[typ]
            meta = table.get(typ, ("-", "-", "-", "unknown"))
            diff_rows.append({
                "designator": typ,
                "old_class": c_old,
                "new_class": c_new,
                "n_flights": flight_counts[typ],
                "n_records": point_counts[typ],
                "engine_type": meta[0],
                "engine_count": meta[1],
                "class": meta[2],
                "source": meta[3],
            })

    diff_rows.sort(key=lambda x: x["n_flights"], reverse=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "designator", "old_class", "new_class", "n_flights", "n_records",
            "engine_type", "engine_count", "class", "source"
        ])
        writer.writeheader()
        writer.writerows(diff_rows)

    print(f"Total types across 3 days: {len(all_types)}")
    print(f"Types with class change: {n_changed_types} ({n_changed_types / len(all_types):.1%})")
    print(f"Total flights across 3 days: {total_flights}")
    print(f"Flights with class change: {n_changed_flights} ({n_changed_flights / total_flights:.2%})")
    print(f"Total position records across 3 days: {total_points}")
    print(f"Position records with class change: {n_changed_points} ({n_changed_points / total_points:.2%})")
    print("\nTop 20 changes by flight count:")
    for i, r in enumerate(diff_rows[:20], 1):
        print(f" {i:2d}. {r['designator']:8s}: {r['old_class']:8s} -> {r['new_class']:8s} | "
              f"{r['n_flights']:5d} flights ({r['n_records']:9d} pts) | "
              f"Eng:{r['engine_type']}{r['engine_count']} Cls:{r['class']}")


if __name__ == "__main__":
    main()
