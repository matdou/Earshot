# Intern task: Eclipse Soundscapes ground-truth pilot

Goal: build a small, independently labelled set of real recordings (audio + exact position + exact
UTC time) on which the localization can later be tested blind. You do not need to touch the search
code; you produce data and labels.

Background: `docs/feasibility.md` (bottom line and section 5), site list `eclipse_soundscapes_gt_sites.csv`
(ask Mathis), handoff notes on the dataset (NASA Eclipse Soundscapes, Zenodo, AudioMoth recorders,
around 2023-10-14 and 2024-04-08).

## Steps

1. **Pick ~20 sites** from the CSV: `upload_issue` empty, `coord_decimals >= 5`, within ~20 km of a
   general-aviation airport (look the airports up on a map). Spread them over several states.
2. **Per site, download only** `CONFIG.TXT`, `file_list.csv` and one daytime WAV (Zenodo record).
   Record in a table (`results/eclipse_pilot/sites.csv`): sample rate, recording schedule (continuous
   or duty-cycled), file length, gain, any files named 1970..., anything odd.
3. **Look and listen**: make a 60-450 Hz spectrogram of each WAV
   (`python -c "from earshot.audio import from_file; from_file('x.wav').save('x.npz')"`, or Audacity's
   spectrogram view). Note every aircraft-like sound: a steady tone that slides down in pitch over
   10-60 s (propeller) or a broad roar (jet). Write the time in the file (s) and type (prop / jet / unsure).
4. **Flight data** for the recording day: `scripts/history/fetch_adsblol_day.sh DAY BBOX OUT` with a box of
   ~30 km around the site (see the script header for the format). Days: 2023-10-12..16, 2024-04-06..10.
5. **Check each heard sound against ADS-B**: using the true site position, list aircraft passing
   within ~5 km during the file (`scripts/history/audit_flights.py` does this; ask for help the first time).
   Mark each sound as matched to a tail number, or unmatched.
6. **Deliverable**: `results/eclipse_pilot/labels.csv` with one row per sound
   (site, file, t_in_file, type, matched_hex, closest_distance_m), plus a one-page summary: how many
   sites have at least one clearly audible prop flyby that ADS-B also shows.

## Rules

- Labels must come from your ears/eyes plus ADS-B, never from running the localizer: the localizer is
  what we will test on them.
- Do not commit audio or ADS-B files (they are gitignored); commit the CSVs and the summary only.
- Do not publish exact site coordinates outside the repo (volunteers' locations).
- Keep sites that share coordinates together, and keep a site's days together, when we later split data.

## Time estimate

About 2-4 days: half for downloads and setup, half for listening and labelling.
