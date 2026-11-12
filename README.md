# Earshot

Find out where and when an outdoor recording was made, from the aircraft you can hear in it.

Aircraft broadcast their position every second (ADS-B), and the archives are public. A propeller plane or a
helicopter passing by leaves a falling tone in a recording (Doppler); a jet leaves a bump in loudness. For any
candidate place and start time, the archived flight tracks say exactly which tones and bumps the recording should
contain, and when. Earshot scores how well the recording fits, and turns the score into a probability.

Status: research prototype. It works on rendered recordings (real traffic, real background noise, simulated
aircraft sound) and, with hours of audio rather than minutes, on real public recordings. Numbers and caveats are
below.

## What it does, and how sure it is

Give it a recording and the time it started (a phone's file timestamp is enough). It answers:

- **Was it recorded here?** `python -m earshot verify ... --lat --lon --time`
- **Where was it recorded?** `python -m earshot locate ... --near LAT LON --radius-km 5 --time`

The probability it reports is counted on the recording itself. For a claim: the claimed place and time are scored,
then 150 wrong times at that place and 150 wrong places at that time; p is the share that fit at least as well.
For a search: the best place at the stated time is ranked against the best place the same search finds at 19 or
more wrong times. If the recording had nothing to do with the place and time, it would be one more draw from that
pool, so p is exact (a permutation test: no fitted constant, no count of hypotheses). The smallest p is
1 / (number of wrong ones + 1).

**On real public recordings** (Eclipse Soundscapes, AudioMoth recorders, 2024-04-08; `docs/data_science.md` 4.8).
Their coordinates are typed in by volunteers and can be kilometres off, so the test is internal: a recorder does
not move, and a place chosen from three hours must fit the fourth, which hears other flybys. All 14 sites of
the pilot, four hours each, a 10 x 10 km box around the reported coordinates. A site counts as placed when that
holds for at least three of its four hours (by luck: about 1 site in 2,000):

| Site | Heard | Best place of the four hours | The place chosen without an hour, ranked by that hour among 1,681 places |
|---|---|---|---|
| 912 | propeller aircraft | 100 m from the reported coordinates | best 0.1-0.4 %, four hours of four |
| 756 | propeller aircraft, jets | on the reported coordinates (to 250 m) | best 0.5-0.7 %, three hours of four |
| 755 | jets | 2.25 km from the reported coordinates; the four leave-one-out places within 354 m | best 0.4-2.6 %, four hours of four |
| 917 | propeller aircraft | on the reported coordinates (to 250 m) | best 0.3-0.8 %, three hours of four |
| 910 | propeller aircraft, a helicopter | 500 m from the reported coordinates | best 0.1-0.3 %, three hours of four |
| 921 | propeller aircraft, most of them missed | 250 m from the reported coordinates; not counted as placed | best 0.2 %, two hours of four |
| 8 others | little or nothing | not placed, and nothing claimed | hours do not confirm one another |

**5 of 14 sites placed**, four of them within 500 m of the coordinates the volunteers gave (the fifth, 755,
2.25 km from them).

The command line on the four-hour file of 912, search box centred 1.5 km from the reported point:

```
LOCATED
  best place LAT, LON   start 2024-04-08 15:06:03 UTC
  measured on this recording: the same search at 19 wrong start times found a place fitting as well 0 times (p = 0.05; best place at the stated time 41.8, best at a wrong time 9.8)
  propeller aircraft and helicopters heard where predicted: 9 (C72R at 2.2 km, P28A at 1.0 km, ...); predicted but not heard: 13
```

That place is 181 m from the reported coordinates. At 912, 756, 917 and 910 the acoustics and the volunteer's
coordinates, two independent sources, agree; at 755 the hours agree with each other but not with the reported
coordinates, and which is right is not known. The eight others mostly have no low traffic to hear. One hour is not enough on real audio: of 14 sites, a place found on one half
hour held on the other at two.

**On rendered recordings** (`scripts/rank_eval.py --grade`): 10 of 10 true claims are supported, each at the
smallest p the test can give, and 9 of 300 false ones (3 %; allowed 5 %).

## Three questions (older verdict: a bound from the score alone)

| Question | You give | It needs | On 10 test recordings | Wrong answers |
|---|---|---|---|---|
| **Verify**: was it recorded here, at this time? | place, time | one clear flyby | 10 of 10 true claims supported | 4 of 1,780 false claims supported (0.2 %) |
| **Locate** with the file's timestamp | area (60 km box), time to +-5 s | about 3 aircraft | 7 of 10 located, all within 280 m | 0 of 30 searches with no right answer |
| **Locate blind** | area (60 km box), time to +-1 h | about 4 aircraft | 5 of 10 located, all within 262 m | 0 of 30 searches with no right answer |

The same score answers all three. What changes is how many places and times are tried: the more hypotheses, the
more evidence it takes to rule out luck. A recording with a single flyby cannot be found on a map, but a claim
about it can be checked.

## Quick start

Needs Python 3.10+ and `ffmpeg` on the path (`apt install ffmpeg` / `brew install ffmpeg`); use a virtual
environment (`python3 -m venv .venv && source .venv/bin/activate`).

```bash
pip install numpy scipy pandas pyarrow matplotlib soundfile pillow scikit-learn pytest
```

One day of ADS-B traffic for a region (adsb.lol archive, any day since 2023; a few GB of download):

```bash
python scripts/fetch_adsblol_day.py 2025.07.15 24,50,-125,-66 data/adsb_20250715_conus_low.parquet 15000
```

Was this recorded at this place, starting at this time? Add `--pos-tol 250 --time-tol 5` if the claim is only
that precise:

```bash
python -m earshot verify recording.m4a data/adsb_20250715_conus_low.parquet \
    --lat 32.72799 --lon -96.72247 --time 2025-07-15T21:13:59Z
```

```
SUPPORTED: the recording fits this place and time.
  claim: 32.72799, -96.72247, start 2025-07-15 21:13:59 UTC
  chance that a wrong place or time fits this well: 1 in 29,926,627 (p = 3.3e-08, score 17.2)
  propeller aircraft and helicopters heard where predicted: 1 (B06 at 1.2 km); loudness peaks matched to jets: 9 (of 18 jets passing)
```

Where was it recorded? With the file's timestamp (a phone clock is good to a few seconds):

```bash
python -m earshot locate recording.m4a data/adsb_20250715_conus_low.parquet \
    --near 32.78 -96.80 --radius-km 30 --time 2025-07-15T21:13:59Z --time-tol 5
```

Without a timestamp, give a window instead: `--from 2025-07-15T20:00Z --to 2025-07-15T22:00Z`.

Answers: `SUPPORTED` / `CONTRADICTED` / `UNDETERMINED` for a claim; `LOCATED` / `AMBIGUOUS` / `NO MATCH` for a
search, each with the probability that luck alone would do as well, and the aircraft the answer rests on.
A verification takes about 2 minutes, a search with a timestamp 3-30 minutes, a blind search 10-60 minutes.
`python scripts/explain.py` draws what each aircraft contributes at a given place.

## Results (rendered recordings, 30 minutes each, 10 US regions)

Verify (`scripts/verify_eval.py`, `results/verify_eval/`):

| Claim | Supported | Contradicted | Undetermined |
|---|---|---|---|
| true place and start, exact (10) | 10 | 0 | 0 |
| true, stated 150 m and 3 s off, checked with tolerances (10) | 9 | 0 | 1 |
| false: random place and start (1,500) | 4 | 698 | 798 |
| false: true place, 10-45 min off (80) | 0 | 51 | 29 |
| false: true start, 3-25 km off (200) | 0 | 108 | 92 |

A claim 250 m off is still supported 95 % of the time, 500 m off 88 %, 1 km off 40 %, 2 km off 10 %; 5 s off
95 %, 20 s off or more never.

Locate (`results/e5c_runs/cases_dense_v6_2*.jsonl`, `negatives_v6_2*.json`):

| Recording | With timestamp (+-5 s) | Blind (+-1 h) |
|---|---|---|
| Los Angeles | located, 103 m | located, 103 m |
| Seattle | located, 40 m | located, 40 m |
| Chicago | located, 199 m | located, 262 m |
| Wichita | located, 83 m | located, 123 m |
| New York | located, 280 m | located, 229 m |
| Phoenix | located, 268 m | ambiguous (best guess 144 m off) |
| Dallas | located, 238 m | ambiguous (best guess 202 m off) |
| Denver | ambiguous (best guess 158 m off) | no match |
| Atlanta | no match | no match |
| Ames | no match | no match |
| searches with no right answer (30) | 0 located; highest score 6.9, needed 13.5 | 0 located; highest score 13.1, needed 20.1 |

What these numbers are not: a test on unseen data. The method was developed on these 10 recordings; on 40
held-out ones (`results/e5h/`, with timestamp) 16 were located correctly, 2 located 1.2 and 2.3 km off, 7 were
ambiguous and 15 not matched, and 34 of 40 true claims were supported.

## How it works

1. **Audio** (`earshot/audio.py`, `earshot/loudness.py`): a whitened 40-450 Hz spectrogram, and loudness peaks.
2. **Traffic** (`earshot/adsb.py`, `earshot/traffic.py`): flight tracks around the candidate place, propeller /
   helicopter / jet.
3. **Prediction** (`earshot/physics.py`, `earshot/score.py`): the Doppler curve each aircraft would draw in the
   spectrogram from a given place, with the sound's travel time.
4. **Score** (`earshot/locate.py` `full_score`, `earshot/evidence.py`): for each propeller aircraft or helicopter
   in range, is its curve brighter from here than from 1.5 km away? For each jet, is there a loudness peak when
   it passes? Each answer is a likelihood ratio built from measured probabilities: how often an aircraft at that
   distance is heard (`scripts/fit_likelihoods.py`), how far heard times are from ADS-B times
   (`scripts/timing_error_law.py`), and how often the test matches a wrong flight on this very recording
   (`calibrate_chance`).
5. **Search** (`earshot/locate.py` `search`): a cheap first pass over every place and start, the full score on
   the best 100, a local search around the best 15.
6. **Verdict** (`earshot/verdict.py`): p = number of hypotheses x exp(-score) bounds the chance that a wrong
   answer scores this high. Nothing is tuned to make cases pass.

## Limits

- Needs aircraft with ADS-B passing within a few kilometres: about 4 % of the US has at least one propeller
  aircraft within 2.5 km per half hour (`docs/data_science.md` 3.4). Cities near general-aviation airports and
  under arrival routes work; the open countryside mostly does not.
- A single aircraft gives a line of possible places, not a point: enough to verify, not to locate.
- The probabilities for "how often is an aircraft heard" come from rendered audio. Real flybys are fainter in
  our test (z 4-8 against 10-40), so real recordings need hours where rendered ones need 30 minutes.
- A blind search over more than a day or more than a region needs more evidence, by a known amount (each tenfold
  increase in area or time costs 2.3 points of score).

## Where things are

| | |
|---|---|
| `earshot/` | the method (`locate.py`, `evidence.py`, `verdict.py`) and the command line (`cli.py`) |
| `scripts/` | evaluation, fits, explanations, data; `scripts/README.md` says which is which |
| `docs/data_science.md` | every measurement and finding, with sample sizes |
| `docs/audit_v6.md` | a critical review of the method and what it changed |
| `docs/handoff.md` | current state and next steps |
| `docs/intern_tasks_next.md` | open tasks |
| `tests/` | `python -m pytest -q tests` (3 tests of `case_report` need the rendered cases, see `docs/readme_check.md`) |

Searches write checkpoints in `OUT/.cache`; the same command again resumes. Figures are saved with their data
(`NAME.png`, `NAME.json`, `NAME_plot.npz`) and can be redrawn with `scripts/plot_explain.py`.
Privacy: never commit audio, ADS-B data, or anyone's recording results or coordinates (`results/user_rec/` is
ignored by git).
