# Plan to the final report (scoped version)

Branch `pauline/course-scope`. Goal: a final report the three of us can fully explain, built on the course's models
(quantity, timing, choice, decision under uncertainty) and on one real test set (NYC railcam). Everything else in the
repository stays available but is not part of the main story.

## 1. Scope: what is in, what is out

| In the final report (main text) | Appendix at most | Out |
|:--|:--|:--|
| NBD regression of flyby counts (`course/01_counts.py`) | Eclipse Soundscapes and Australian (A2O) results | blind search for an unknown place (`locate`) |
| Exponential / Weibull / Weibull-gamma waits (`course/02_timing.py`) | simulated (rendered) recordings | Numba kernels, benchmarks, detector versions v1/v2/v2.1 |
| Logit of P(heard) (`course/03_detection.py`) | one paragraph on how the detector works (Doppler line, z-score) | per-aircraft clock offsets, the earlier likelihood-ratio score |
| Test + predicted power + cost-based verdict (`course/04_decision.py`) | the wrong-place check (`results/progress/verify_wrong_place_v2.1.json`) | YouTube webcam ranking, viewer |
| Random day effect + posterior update (from Jules's `scripts/detection_mixed.py`) | | |

Rule for the final report: **each number in the main text comes from a `course/` script that one of us can explain
line by line.** Results from the larger pipeline can be cited in the appendix, labelled as such.

## 2. Work packages

Owners are suggestions to discuss.

### WP1. Cost-based verdict: decision 1 (Pauline)
- Costs: false support c_FS (largest), false contradiction c_FC, escalation c_E (an analyst's time).
- After a clip is not supported: posterior P(claim true | not supported) = pi (1 - power) / (pi (1 - power) + (1 - pi)(1 - 0.04)),
  with a prior pi that the claim is true. Contradict if the expected cost of contradicting (c_FC x posterior) is below c_E,
  otherwise escalate.
- Output: the power threshold as a function of c_FC / c_E and pi; a trade-off curve (share escalated vs false contradictions)
  on NYC clips; a 3 x 3 table of outcomes (support / contradict / escalate vs true / false claim).
- False claims for the table: wrong clocks (exact) and, to be honest about the limit, wrong places 1 and 3 km away.
- Course link: decision under uncertainty, posterior analysis.

### WP2. How long to record: decision 2 before the clip exists (Pauline + Mathis)
- From the NBD regression: expected number of aircraft at a place and hour; from the logit: P(heard) by distance;
  combine (simulation is fine) into P(supported) as a function of recording length t.
- Output: "minutes needed for 80 % power" by hour of day, for a busy place and a typical place; check on NYC by
  comparing with 04_decision.py's observed support rates.
- Course link: quantity and timing models used for a decision.

### WP3. Heterogeneity in detection (Jules)
- Random day (stream) intercept in the logit, from `scripts/detection_mixed.py`, kept to NYC and rewritten as a short
  `course/05_day_effect.py`.
- Use it in the power: average over the day effect (power drops on bad days), and update the day effect from the first
  minutes of a clip (posterior of the day effect, then the power for the rest of the clip).
- Output: calibration of the power with and without the day effect, on held-out streams.
- Course link: unobserved heterogeneity (the same idea as gamma in the NBD), Bayesian posterior analysis.

### WP4. Robustness and limits (Mathis)
- Independence of the wrong clocks in the power formula: compare with an empirical P(W < k) taken from the 24 wrong clocks.
- Close-jet misfit in the logit (jets < 1 km heard less than predicted): an indicator for take-off / landing, or a
  distance-band term.
- Wrong-place limit (1 km: 33 % supported): state it clearly as the method's spatial resolution.
- Optional: a second camera with a position verified by hand (Google Maps / Earth), to test the logit and the power
  away from New York.

### WP5. Optional extension: which hours to record (bandit)
- If time allows: choosing which camera / hour to record as a multi-armed bandit (reward = conclusive clip), with
  Thompson sampling on Beta posteriors. Only if WP1 to WP4 are done.

## 3. Final report outline (about 8 pages)

1. Problem and the two decisions (1 page)
2. Data (half a page)
3. Models: counts, waits, detection with day effect (3 pages, one table and one figure each)
4. Decisions: test, power, cost-based verdict, how long to record (2.5 pages)
5. Limits and what we would do next (half a page)
6. Reproducibility and AI-use statement
Appendix: the larger pipeline (detector, other datasets), labelled as exploratory.

## 4. Timeline (adjust to the real deadline)

| When | What |
|:--|:--|
| Week 1 | Team meeting: agree on the scope table above. Each person re-runs the `course/` scripts and can explain them. WP1 and WP3 start. |
| Week 2 | WP1, WP2, WP3 results; WP4 checks. Freeze numbers. |
| Week 3 | Write the report from the outline; figures from `course/` only; AI-use statement completed by each member. |

## 5. Things to agree on as a team first

- That the main text is limited to the scope table (Mathis wrote most of the larger pipeline: this keeps his work, but
  as an appendix).
- Whether `pauline/course-scope` is merged into `main`, or kept as the report branch.
- The exact AI-use statement (the course requires describing prompts, which parts, and how outputs were adapted).
