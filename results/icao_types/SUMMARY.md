# Aircraft Type Classification: ICAO Doc 8643 vs Heuristic Regexes (Task T25)

## 1. Question & Hypothesis

The acoustic solver distinguishes between aircraft categories:
- **`jet`**: broadband noise profile, evaluated by jet loudness timing (`earshot/loudness.py`);
- **`prop`**: propeller harmonic tones (`earshot/evidence.py`, `earshot/trackscore.py`);
- **`rotor`**: helicopter/gyrocopter blade-pass fundamental and harmonics;
- **`unknown`**: unconstrained harmonic search.

In v6.2, `earshot/adsb.py:engine_class` relies on two heuristic regular expressions:
1. `_JET`: a prefix pattern list of known jet models (`A3\d\w|B7\d\w|CRJ\w|...`).
2. Helicopter regex: `^(R22|R44|R66|EC\d\d|H\d\d\w|AS\d\d|B06|B407|B412|B429|S76|S92|A109|A119|A139|AW\d\d\d|EXPL|UH\d+|MD\d\d)`.
3. Default: any type not matching `_JET` or the helicopter regex defaults to `prop`.

**Hypothesis:** The heuristic regular expressions misclassify:
- Jets not covered by the working list (military jets, business jets) as `prop`.
- Helicopters not covered by the regex as `prop`.
- Helicopters matching jet prefixes (specifically AgustaWestland `A109`, `A119`, `A139` matching `A1\d\w` in `_JET`) as `jet`.
- Unpowered craft (gliders `GLID`, balloons `BALL`) as `prop`.

Implementing an authoritative table from **ICAO Doc 8643** (`earshot/data/icao_types.csv` and `engine_class_8643`) provides exact engine type (`J`, `T`, `P`, `E`), engine count, and class (`L`, `H`, `G`, `A`, `S`, `T`).

---

## 2. Sample & Method

- **Sample:** All ADS-B flight reports across three full CONUS days:
  - `data/adsb_20250715_conus_low.parquet` (summer weekday: 45,508 aircraft, 35,905,037 reports)
  - `data/adsb_20250712_conus_low.parquet` (summer weekend: 43,595 aircraft, 30,947,880 reports)
  - `data/adsb_20250115_conus_low.parquet` (winter weekday: 34,085 aircraft, 22,880,815 reports)
  - **Total:** 810 unique aircraft type codes, 123,188 aircraft flights `(day, hex)`, and 89,733,732 position records.

- **Data Sources:**
  - `earshot/data/icao_types.csv`: 2,729 unique ICAO Doc 8643 designators containing:
    - `designator`: ICAO 2-4 character code.
    - `engine_type`: `J` (Jet), `T` (Turboprop/Turboshaft), `P` (Piston), `E` (Electric), `R` (Rocket), `-` (unpowered).
    - `engine_count`: `1`, `2`, `3`, `4`, `6`, `8`, `C`, `0`.
    - `class`: `L` (Landplane), `H` (Helicopter), `G` (Gyrocopter), `A` (Amphibian), `S` (Seaplane), `T` (Tiltrotor), `-`.
    - `source`: `doc8643`, `doc8643_special`, `doc8643_alias`, `non_aircraft`, `doc8643_uav`.
  - ADS-B special categories and non-aircraft identifiers (`BALL`, `GLID`, `GYRO`, `PARA`, `ULAC`, `DRON`, `ZZZZ`, `SHIP`, `TWR`, `SPKR`, `CC11`, `KODI`, `M700`, `SB2C`, `VFHC`, `P8 ?`, `JAS4`) were catalogued and verified against manufacturer registries and FAA Mode-S assignments.

- **Classification Rules for `engine_class_8643`:**
  1. If `class in ("H", "G")` (Helicopters and Gyrocopters): $\to$ `rotor`.
  2. If `engine_type in ("J", "R")` (Jets and Rockets): $\to$ `jet`.
  3. If `engine_type in ("P", "T", "E")` (Pistons, Turboprops, Electric props): $\to$ `prop`.
  4. If unpowered or non-aircraft: $\to$ `unknown`.

---

## 3. Results

### Overall Impact

| Metric | Total Sample | Changed | Share (%) |
|---|---|---|---|
| **Aircraft Types** | 810 | 109 | 13.5% |
| **Aircraft Flights `(day, hex)`** | 123,188 | 3,448 | 2.80% |
| **Position Records** | 89,733,732 | 2,441,335 | 2.72% |

### Top 20 Most Frequent Changes

| Rank | Designator | Old Class | New Class | Flights | Records | Engine | Class | Model / Aircraft Name |
|---|---|---|---|---|---|---|---|---|
| 1 | `H60` | `prop` | `rotor` | 980 | 561,543 | T2 | H | Sikorsky UH-60 / S-70 Black Hawk |
| 2 | `T38` | `prop` | `jet` | 323 | 374,521 | J2 | L | Northrop T-38 Talon supersonic jet trainer |
| 3 | `E545` | `prop` | `jet` | 173 | 103,114 | J2 | L | Embraer Praetor 500 / Legacy 450 jet |
| 4 | `H47` | `prop` | `rotor` | 161 | 77,081 | T2 | H | Boeing CH-47 Chinook tandem helicopter |
| 5 | `E45X` | `prop` | `jet` | 155 | 212,895 | J2 | L | Embraer Praetor 600 twin-jet |
| 6 | `A119` | `jet` | `rotor` | 126 | 122,286 | T1 | H | AgustaWestland AW119 Koala helicopter |
| 7 | `E550` | `prop` | `jet` | 114 | 54,586 | J2 | L | Embraer Legacy 500 business jet |
| 8 | `HAWK` | `prop` | `jet` | 113 | 73,623 | J1 | L | BAE Hawk military jet trainer |
| 9 | `A139` | `jet` | `rotor` | 100 | 55,997 | T2 | H | AgustaWestland AW139 helicopter |
| 10 | `B505` | `prop` | `rotor` | 97 | 81,493 | T1 | H | Bell 505 Jet Ranger X helicopter |
| 11 | `GA5C` | `prop` | `jet` | 92 | 40,535 | J2 | L | Gulfstream G500 / G600 twin-jet |
| 12 | `GA6C` | `prop` | `jet` | 80 | 29,661 | J2 | L | Gulfstream G600 twin-jet |
| 13 | `A109` | `jet` | `rotor` | 64 | 51,088 | T2 | H | AgustaWestland AW109 helicopter |
| 14 | `G150` | `prop` | `jet` | 60 | 27,644 | J2 | L | Gulfstream G150 business jet |
| 15 | `H64` | `prop` | `rotor` | 55 | 21,604 | T2 | H | Boeing AH-64 Apache attack helicopter |
| 16 | `F5` | `prop` | `jet` | 46 | 24,529 | J2 | L | Northrop F-5 Tiger II supersonic fighter |
| 17 | `GLID` | `prop` | `unknown` | 43 | 81,547 | -0 | L | Unpowered glider / sailplane |
| 18 | `B212` | `prop` | `rotor` | 35 | 30,693 | T2 | H | Bell 212 Twin Huey helicopter |
| 19 | `E35L` | `prop` | `jet` | 34 | 16,107 | J2 | L | Embraer Legacy 450/500 variant |
| 20 | `P8` | `prop` | `jet` | 32 | 9,079 | J2 | L | Boeing P-8 Poseidon maritime patrol jet |

---

## 4. Analysis & Discussion

### 1. The AgustaWestland Jet Prefix Collision (`jet` $\to$ `rotor`)
In the original implementation:
```python
_JET = re.compile(r"^(A3\d\w|A2\d\w|A1\d\w|...")
```
The regex matched any code starting with `A1` followed by a digit and a character. Consequently, popular twin-turbine helicopters:
- `A119` (126 flights)
- `A139` (100 flights)
- `A109` (64 flights)
- `A169` (24 flights)

were matched by `_JET` and incorrectly classified as `jet` rather than `rotor`. Because `_JET` was evaluated before the rotor regex in `engine_class`, the rotor pattern never reached them. Under Doc 8643, all 315 flights correctly map to `rotor`.

### 2. Missing Helicopters (`prop` $\to$ `rotor`)
The old helicopter regex required specific prefixes (`H\d\d\w`, `B06`, `B407`, etc.):
- `H60` (Black Hawk): has only 3 characters (`H` + 2 digits, no 4th letter), missing `H\d\d\w` $\to$ 980 flights misclassified as `prop`.
- `H47` (Chinook): 161 flights misclassified as `prop`.
- `H64` (Apache): 55 flights misclassified as `prop`.
- `B505` (Bell 505) and `B212` (Bell 212): missed by `B06|B407|B412|B429` $\to$ 132 flights misclassified as `prop`.

### 3. Missing Military and Corporate Jets (`prop` $\to$ `jet`)
High-performance jets not included in `_JET` defaulted to `prop`:
- Military trainers and fighters (`T38`, `HAWK`, `F5`, `P8`, `F16`, `T45`): 544 flights.
- Modern corporate jets (`E545`, `E45X`, `E550`, `GA5C`, `GA6C`, `G150`): 674 flights.

Treating these high-speed jets as props causes the solver to expect Doppler propeller harmonics and apply silence penalties when tones are absent.

### 4. Gliders and Balloons (`prop` $\to$ `unknown`)
Unpowered craft (`GLID`: 43 flights, 81,547 positions; `BALL`: 34 flights) previously defaulted to `prop`. Under Doc 8643 they have 0 engines and map to `unknown`.

---

## 5. Deliverables & Acceptance

- `earshot/data/icao_types.csv`: complete lookup table with 2,729 aircraft types.
- `earshot/adsb.py`: implemented `engine_class_8643(type_code: str)` beside existing `engine_class(type_code: str)` (preserving existing behavior).
- `scripts/icao_types_diff.py`: reproducible runner comparing both classifiers.
- `results/icao_types/diff.csv`: full difference table covering all 109 changed types.
- `tests/test_icao_types.py`: test suite validating table structure, coverage, and classification accuracy.
