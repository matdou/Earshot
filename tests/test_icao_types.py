"""Tests for ICAO Doc 8643 type classification (Task T25)."""
import csv
from pathlib import Path

import pytest

from earshot.adsb import engine_class, engine_class_8643, _load_icao_table

ROOT = Path(__file__).resolve().parents[1]


def test_icao_table_structure_and_presence():
    """Verify earshot/data/icao_types.csv exists and contains required fields."""
    csv_path = ROOT / "earshot/data/icao_types.csv"
    assert csv_path.exists(), "icao_types.csv not found"

    table = _load_icao_table()
    assert len(table) >= 2700, f"Expected >= 2700 types, got {len(table)}"

    # Check key designators
    for des in ("C172", "B738", "H60", "A139", "T38", "GLID"):
        assert des in table, f"Missing designator: {des}"
        et, ec, cls, src = table[des]
        assert et in ("J", "T", "P", "E", "R", "-"), f"Invalid engine type: {et}"
        assert cls in ("L", "S", "A", "H", "G", "T", "-"), f"Invalid class: {cls}"


def test_engine_class_8643_known_aircraft():
    """Verify classifications for standard jets, props, rotors, and edge cases."""
    # Jets
    assert engine_class_8643("B738") == "jet"
    assert engine_class_8643("A320") == "jet"
    assert engine_class_8643("T38") == "jet"
    assert engine_class_8643("P8") == "jet"
    assert engine_class_8643("E545") == "jet"

    # Propellers
    assert engine_class_8643("C172") == "prop"
    assert engine_class_8643("P28A") == "prop"
    assert engine_class_8643("PC12") == "prop"
    assert engine_class_8643("KODI") == "prop"
    assert engine_class_8643("M700") == "prop"

    # Rotors (including ones misclassified as jet or prop in v6.2)
    assert engine_class_8643("R44") == "rotor"
    assert engine_class_8643("H60") == "rotor"
    assert engine_class_8643("H47") == "rotor"
    assert engine_class_8643("A109") == "rotor"
    assert engine_class_8643("A119") == "rotor"
    assert engine_class_8643("A139") == "rotor"
    assert engine_class_8643("B505") == "rotor"

    # Unpowered / unknown
    assert engine_class_8643("GLID") == "unknown"
    assert engine_class_8643("BALL") == "unknown"
    assert engine_class_8643("") == "unknown"
    assert engine_class_8643(None) == "unknown"
    assert engine_class_8643("NONEXISTENT_TYPE_XYZ") == "unknown"


def test_existing_engine_class_unchanged():
    """Verify existing engine_class is completely untouched to preserve frozen v6.2 scoring."""
    # Original behavior had these bugs/heuristics:
    assert engine_class("H60") == "prop"  # missed by helicopter regex
    assert engine_class("A119") == "jet"  # matched by A1\d\w in _JET
    assert engine_class("A139") == "jet"  # matched by A1\d\w in _JET
    assert engine_class("T38") == "prop"  # not in _JET working list
    assert engine_class("GLID") == "prop"  # defaulted to prop


def test_diff_csv_integrity():
    """Verify results/icao_types/diff.csv exists and lists top expected changes."""
    diff_path = ROOT / "results/icao_types/diff.csv"
    assert diff_path.exists(), "diff.csv not found"

    with open(diff_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    assert len(rows) >= 100, f"Expected >= 100 diff rows, got {len(rows)}"

    diff_map = {r["designator"]: (r["old_class"], r["new_class"]) for r in rows}
    assert diff_map["H60"] == ("prop", "rotor")
    assert diff_map["T38"] == ("prop", "jet")
    assert diff_map["A119"] == ("jet", "rotor")
    assert diff_map["A139"] == ("jet", "rotor")
    assert diff_map["GLID"] == ("prop", "unknown")
