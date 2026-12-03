# eclipse_compare

- `summary.csv`, `curves_<esid>.npz` (scripts/eclipse_compare.py): the volunteers' point, the earlier joint search's
  place and ours, judged with detector v2 on 4 h of audio.
- `fine_<esid>.npz/.json` (scripts/eclipse_finegrid.py): 100 m grid, +-1 km, common thresholds.
- `found_gt.csv`: the place and clock used as ground truth for an Eclipse site, found from the audio. Offsets in m
  east/north of the volunteers' point (dx_m, dy_m), start_utc = the corrected start of the recording (use it, not the file name's time); clock_s = start_utc minus the file name's start (sign checked), kept to see each recorder's drift. The place is the
  centre of the main region within 1 pass of the best (more stable than the single best cell, one of many ties);
  pos_sd_* is the spread of that region. Read it with `found_gt(esid)` in scripts/eclipse_search.py. Sites: 755, 756, 757, 786, 912, 921.

Leave one hour out (fine_<esid>.json): the place found from 3 hours did not beat the volunteers' point on the 4th
hour at any of the 6 sites (held-out passes heard: place <= volunteers' point in 23 of 24 hours), and the per-hour
places scatter by 170-520 m. So dx_m, dy_m = 0 (the volunteers' point); the audio's place is kept as audio_dx_m,
audio_dy_m for reference. The clocks (start_utc) are kept: they are far above chance at every site.
