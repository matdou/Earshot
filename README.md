# Earshot

Find out where an outdoor recording was made, from the aircraft you can hear in it.

Aircraft broadcast their position every second (ADS-B) and the archives are public. A propeller plane or a
helicopter passing by leaves a falling tone in a recording (Doppler); a jet leaves a bump in loudness. For any
candidate place and start time, the archived flight tracks say which tones and bumps the recording should contain,
and when. Earshot scores how well the recording fits, and measures on the same recording how often a wrong place
or a wrong time fits as well, giving an exact permutation p-value. Columbia ORCS E4200 (probability models) project;
team: Mathis Doutre, Jules Charrier, Pauline Arrighi. Status: research prototype.

## Quick start

Python 3.10+ and `ffmpeg` on the path; use a virtual environment.

```bash
pip install numpy scipy pandas pyarrow matplotlib soundfile pillow scikit-learn numba pytest
python -m pytest -q                       # all tests, under a minute, no data needed
```

One day of ADS-B traffic (adsb.lol archive, a few GB of download, stored under `data/`):

```bash
python scripts/fetch_adsblol_day.py 2025.07.15 24,50,-125,-66 data/adsb_20250715_conus_low.parquet 15000
```

The two questions:

```bash
# is this recording from this place and time?  -> SUPPORTED / CONTRADICTED / UNDETERMINED, with p
python -m earshot verify recording.m4a data/adsb_20250715_conus_low.parquet --lat 32.73 --lon -96.72 --time 2025-07-15T21:13:59Z
# where in this 5 km box was it made?           -> LOCATED / NO MATCH, with p
python -m earshot locate recording.m4a data/adsb_20250715_conus_low.parquet --near 32.78 -96.80 --radius-km 5 --time 2025-07-15T21:13:59Z
```

`--time` is the time of the first sample. Main evaluations: `scripts/rank_eval.py --grade` (verify),
`scripts/locate_eval.py` (locate), `scripts/eclipse_joint.py --site N` (real public recordings); see
`scripts/README.md` and "Running things" in `docs/handoff.md`.

## Repo map

| Path | What |
|---|---|
| `earshot/` | the package: `locate.py` + `evidence.py` (score, likelihood ratios), `kernel.py` (numba inner loop), `cli.py` (`verify`, `locate`, p-values), inputs (`audio`, `loudness`, `adsb`, `traffic`, `physics`, `terrain`), `rotor.py` (helicopter tests) |
| `scripts/` | data fetching, fits, evaluations, figures, grouped by stage in `scripts/README.md` |
| `results/` | small text outputs (json/csv/md) of each script; index in `results/README.md`; superseded runs in `results/archive/` |
| `report/` | course reports: `progress_report.md` (+ PDF, figures from `scripts/report_figures.py`) |
| `docs/` | handoff, lab notebooks, how the Doppler test works (`doppler.md`); index in `docs/README.md` |
| `tests/` | `python -m pytest -q` |
| `data/` | **local only, git-ignored**: ADS-B days, audio, site coordinates |

## Headline results

| Test | Result | Folder |
|---|---|---|
| verify, 10 rendered recordings (real traffic and noise, simulated aircraft) | 10 of 10 true claims supported; 9 of 300 false claims supported (3 %, allowed 5 %) | [`results/rank_eval_grade/`](results/rank_eval_grade/) |
| locate, same cases | 10 of 10 found, median error 152 m; 9 of 10 wrong starts rejected; 1-10 min on 4 cores | [`results/locate_eval/`](results/locate_eval/) |
| real recordings, Eclipse Soundscapes (14 pilot sites, 4 h each) | 5 sites placed (hours agree with each other), 4 within 500 m of the reported point | [`results/eclipse_joint/`](results/eclipse_joint/) |
| 20 more Eclipse sites, picked by traffic | 7 more placed; 12 of 34 overall | [`results/eclipse_more/`](results/eclipse_more/), [`results/ab_law_alt292/`](results/ab_law_alt292/) |
| detection law refitted on 292 real flybys (A/B) | far better likelihood, but places no more sites: rendered law kept | [`results/ab_law/`](results/ab_law/), [`results/detection_models/`](results/detection_models/) |
| why sites fail | ~1/3 a fragile clock search; the rest hear almost nothing the archive predicts | [`results/site_failures/`](results/site_failures/), [`results/triage/`](results/triage/) |
| Australian Acoustic Observatory (GPS clocks) | 3 of 11 site-days placed; traffic too thin | [`results/a2o_locate/`](results/a2o_locate/), [`results/a2o_targeted/`](results/a2o_targeted/) |
| YouTube webcams, NYC railcam (20 streams, 186 h; camera at Spuyten Duyvil, Bronx, about 40.877, -73.918) | at the true position (contrast detector, heard = tonal only): verify 17 of 20 (null 3 of 40); heard 900 of 2,733 low passes, 757 above chance (null 5.2 %; clock from the other hours' audio, +-1 s slack); joint position + clock fit from the audio lands a median 71 m from the camera per stream (19 of 20 within 160 m; pooled 50 m; truth-blind pass selection: median 100 m), clock pinned to about +-0.5 s | [`results/youtube_nyc20/`](results/youtube_nyc20/) |
| course models: counts, waiting times | NBD / Weibull fits of close flybys | [`results/count_models/`](results/count_models/), [`results/timing_models/`](results/timing_models/) |

Details, numbers and caveats: `docs/lab_notebook.md` (results narrative), `docs/data_science.md` (every
measurement), `docs/handoff.md` (current state and next steps).

## Data rules

- Never commit audio, ADS-B data or private recordings. Public camera positions may be given at about 100 m
  (3 decimals); volunteer and private recording sites stay out of git. Results give offsets in metres; exact
  site lists live in `data/` (git-ignored).
- Keep the repo light: no npz, png, wav, logs in `results/` (they are git-ignored); regenerate them locally.
- See `CONTRIBUTING.md` for the branch / PR workflow.
