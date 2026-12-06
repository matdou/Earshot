# course/: the analysis behind the reports, at course level

Four short scripts, one per course topic. Each reads data tables already committed in the repository and runs in
seconds (`pip install numpy pandas scipy statsmodels matplotlib pyarrow`):

| Script | Course topic | Question | Output |
|:--|:--|:--|:--|
| `01_counts.py` | Poisson / NBD regression | how many close propeller flybys in 30 min at a place? | `results/counts.json`, `figures/counts.png` |
| `02_timing.py` | exponential / Weibull / Weibull-gamma | how long until the first close flyby? | `results/timing.json`, `figures/timing.png` |
| `03_detection.py` | logistic regression | is a passing aircraft heard in the recording? | `results/detection.json`, `figures/detection.png` |
| `04_decision.py` | hypothesis test, predicted power | support the claim? is the clip conclusive? | `results/decision.json`, `figures/decision.png` |

```bash
for s in course/0*.py; do python -I "$s"; done
```

Data: `results/exposure/dispersion_counts.csv` (12,000 ADS-B counts) and `results/detect_v2/passes_v2.1.parquet`
(one row per aircraft pass in the NYC railcam streams, with the detector's score at the true and 24 wrong clocks).
The detector itself (`earshot/`) is treated as a measurement tool. Report: `report/progress_report_scoped.md`;
plan: `report/final_report_plan.md`.
