# eclipse_compare

- `summary.csv`, `curves_<esid>.npz` (scripts/eclipse_compare.py): the volunteers' point, the earlier joint search's
  place and ours, judged with detector v2 on 4 h of audio.
- `fine_<esid>.npz/.json` (scripts/eclipse_finegrid.py): 100 m grid, +-1 km, common thresholds.
- `found_gt.csv`: the place and clock used as ground truth for an Eclipse site, found from the audio. Offsets in m
  east/north of the volunteers' point (dx_m, dy_m), clock offset in s (dt to add to the file's start). The place is the
  centre of the main region within 1 pass of the best (more stable than the single best cell, one of many ties);
  pos_sd_* is the spread of that region. Site 755: (-167, +244) m, dt = 0 s (range -3.5..+1.5 s in the region).
