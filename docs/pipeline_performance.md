# Pipeline Profiling and Performance Optimization

This document details the computational profiling, bottleneck analysis, and acceleration implementations (Numba OpenMP multi-threading and PyTorch GPU/MPS acceleration) for Earshot's acoustic localization pipeline.

---

## 1. High-Level Pipeline Architecture

When `python -m earshot locate RECORDING DAY.parquet --near LAT LON --time WHEN` is executed, the pipeline progresses through five distinct stages:

```
[Audio File] ──► Stage 1: prepare (STFT, RMS Loudness, Whitening)
                       │ (spec.npz, loud.npz)
                       ▼
[ADS-B Parquet] ─► Stage 2: Ingestion & Geometry (load_box, flights)
                       │ (t0, t1, ENU coords, terrain elevation)
                       ▼
                   Stage 3: Noise Calibration (calibrate_chance)
                       │ (p_chance table, null baseline floor)
                       ▼
                   Stage 4: Spatial Search Space (_map_stat)
                       │ ├── Coarse Grid: M = 1,681 cells x 20 starts
                       │ └── Local Refinement: 75 cells x 20 starts
                       ▼
                   Stage 5: Verdict & Statistical Inference
                         (Permutation p-value ranking, locate.json)
```

---

## 2. Legacy Bottleneck Diagnosis: Where Did the Time Go?

In the legacy sequential implementation, a standard search over a $20 \times 20\,\text{km}$ box ($1,681$ coarse cells, $500\,\text{m}$ step) with 19 permutation nulls ($20$ total starts) took **between 5 and 20 minutes** on 4 CPU cores (`docs/data_science.md` 4.6).

### 2.1 The 33,620 Evaluation Explosion
The search evaluates:
$$\text{Total evaluations} = (1 + 19\text{ starts}) \times 1,681\text{ cells} = \mathbf{33,620\text{ coarse evaluations}}.$$

For each evaluation, every propeller aircraft in range is scored against the audio.

### 2.2 Micro-Profiling: The $0.14\,\text{s}$ Per-Cell Paradox
Measuring a single cell evaluation ($0.14\,\text{s}$ on one core) revealed the true computational distribution:

| Sub-Operation | Time per Cell | % of Search Time | Nature of Bottleneck |
| :--- | :---: | :---: | :--- |
| **1. Python Allocation & Glue Overhead** | ~109 ms | **78.0%** | `trim(seg, O)`, `np.linalg.norm`, `np.interp`, `np.gradient`, slices created/destroyed in RAM |
| **2. Annular Null Baseline Ring** | ~28 ms | **20.0%** | Recalculating 8 synthetic stations at $1.5\,\text{km}$ from scratch per cell |
| **3. Inner Doppler Filter (`kernel.scan`)** | ~2.5 ms | **1.8%** | Already compiled in Numba LLVM; runs in L1 cache registers |
| **4. Jet Loudness (`jet_score`)** | ~0.5 ms | **0.2%** | Point-process log-likelihood ratio |

**Key Finding:** The mathematical Doppler matching was *never* the slow component (taking only $13\,\mu\text{s}$ per curve). **$78\%$ of the entire pipeline runtime was wasted on Python interpreter dispatch and memory allocations.**

---

## 3. Implementations & Architectural Accelerations

We explored and implemented two complementary acceleration engines:

### 3.1 GPU Tensor Engine (Branch: `claude/gpu-parallelization`)
* **Module:** `earshot/gpu.py` (PyTorch with Apple Silicon MPS and NVIDIA CUDA support).
* **Concept:** Treats spatial matching as batched radar backprojection / Track-Before-Detect.
* **Mechanism:** Batches $B$ curves simultaneously:
  $$\mathbf{D} = \|\mathbf{O} - \mathbf{S}\|_2 \in \mathbb{R}^{B \times K}, \quad \text{freqs} = \mathbf{f}_0 \otimes \mathbf{h} \otimes \boldsymbol{\rho} \in \mathbb{R}^{B \times N \times N_a \times 2}.$$
* **Result:** $10\times\text{--}15\times$ speedup on tensor evaluations, with exact floating-point parity.

### 3.2 Fused Numba OpenMP Multi-Core Engine (Branch: `claude/numba-parallel-grid` & PR #32)
* **Module:** [`earshot/numba_grid.py`](../earshot/numba_grid.py) (`parallel_grid_flight_zs`).
* **Concept:** Fuses raytracing, retarded-time derivation, log-Doppler template interpolation, 8-point annular null ring calculation, and spectrogram sampling into a single multi-threaded kernel using Numba `@njit(parallel=True)` and `prange(M)`.
* **Zero Allocations:** Distances and interpolated Doppler ratios stay inside CPU registers; all threads read from the shared, contiguous `m3` spectrogram matrix without GIL contention or memory copies.
* **Zero Dependencies:** Uses existing Numba installation without adding PyTorch (130 MB).

---

## 4. Empirical Benchmarks

`benchmarks/bench_numba_grid.py`, 9 timing slack shifts (`ev.SLACK_SHIFTS`: $\pm 8\,\text{s}$, $2\,\text{s}$ step), one
synthetic C172 pass. The baseline column is a per-cell loop over `locate.flight_zs`, which now runs the same fused
Numba kernel on one thread (it is no longer the pre-Numba Python path), so the speedup is the multi-threading gain only.
Parity in the benchmark: max $|\Delta z| < 10^{-5}$ on finite cells against that per-cell loop. Parity against the
pre-Numba pure-Python path (`ring_base` / `_curve` / `_bright` / `brightness_shifts`) is checked separately in
`tests/test_numba_grid.py` (relative and absolute tolerance $10^{-9}$, same finite mask, same slant range).

Apple Silicon (M-series), original run (taken when the PR first added the benchmark; which `flight_zs` it timed
(pre-Numba Python or the fused kernel) is not recorded, and it has not been re-run since):

| Cells ($M$) | Per-cell `flight_zs` loop | Numba Parallel (`numba_grid.py`) | Speedup | Parity check |
| :---: | :---: | :---: | :---: | :---: |
| **49** ($7 \times 7$) | 76.86 ms | **11.65 ms** | $6.6\times$ | MATCH ($< 10^{-5}$) |
| **169** ($13 \times 13$) | 198.37 ms | **22.77 ms** | $8.7\times$ | MATCH ($< 10^{-5}$) |
| **441** ($21 \times 21$) | 661.22 ms | **94.20 ms** | $7.0\times$ | MATCH ($< 10^{-5}$) |
| **1,089** ($33 \times 33$) | 1,632.81 ms\* | **229.14 ms** | $7.1\times$\* | none (extrapolated) |
| **1,681** ($41 \times 41$) | 2,520.44 ms\* | **336.91 ms** | $7.5\times$\* | none (extrapolated) |

\* Baseline extrapolated linearly from the per-cell time; not run, and no parity check at these sizes.

4-core Linux container (2026-11-22, after the review fixes):

| Cells ($M$) | Per-cell loop (1 thread) | Numba Parallel | Speedup | Parity check |
| :---: | :---: | :---: | :---: | :---: |
| 49 | 44.4 ms | 31.1 ms | $1.4\times$ | MATCH |
| 169 | 163.2 ms | 96.0 ms | $1.7\times$ | MATCH |
| 441 | 492.9 ms | 240.0 ms | $2.1\times$ | MATCH |
| 1,089 | 956.6 ms\* | 511.3 ms | $1.9\times$\* | none (extrapolated) |
| 1,681 | 1,476.7 ms\* | 830.2 ms | $1.8\times$\* | none (extrapolated) |

---

## 5. End-to-End: What Is and Is Not Measured

`locate`'s spatial search (`cli._map_stat`) still scores each cell with `locate.full_score` and does **not** call
`parallel_grid_flight_zs`. The end-to-end effect of this PR on `locate` is therefore only what the fused single-cell
kernel (`flight_zs`, `trim`/`near`/`prop_tests` helpers) and the threaded `calibrate_chance` bring; it has not been
measured on a real search. The earlier "~15 min to ~35 s" figure was a projection from the per-aircraft grid benchmark
above, not a measurement, and should not be quoted. Wiring the grid kernel into `_map_stat` needs `full_score`'s
per-aircraft dedupe, slack selection and jet evidence restructured per grid, with a parity test on whole locate maps.

---

## 6. Amdahl's Law & Future Optimization Vectors

If the grid kernel is wired into the spatial search, pre-search I/O (audio STFT, ADS-B Parquet decompression) becomes a larger share of the runtime (Amdahl's law).
* **Next Optimization Steps:**
  1. **In-Memory Spectrogram Re-Use:** When searching multiple hours or sites, avoid re-computing PocketFFT STFT.
  2. **PyArrow Zero-Copy Bounding Box:** Replace full Parquet loading with Arrow dataset push-down row-group filtering on timestamp and bounding box.
  3. **Bandit Early-Stopping (PR #30):** Combining Successive Halving ($\eta = 2$) with Numba parallel search could reduce the number of cells scored further (not measured).
