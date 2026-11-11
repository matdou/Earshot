# T12 Bug Hunt: Caches, Keys, Mutable Defaults, and Time Windows

Following the baseline bug discovery (where caching spatial baselines under aircraft `hex` rather than track piece corrupted multi-piece trajectory scoring; see `docs/data_science.md` §2.1), this audit systematically investigates all similar patterns across the codebase:
- Dictionaries and caches keyed by `hex`, `id()`, rounded floats, or names.
- Mutable defaults in functions or classes.
- Multiple pieces of one aircraft treated as one vs separate.
- Off-by-one and boundary conditions in time windows (`inside`, `trim`, `tol`).

---

## 1. Summary of Suspects & Findings

| # | Place | Suspicion | Verdict | Regression Test |
|---|---|---|---|---|
| **1** | `earshot/trackscore.py:27-38` (`_MAX3`) | `_MAX3` is a module-level dict keyed by `id(logpow)`. In CPython, memory addresses of freed objects can be recycled, risking stale cache collisions. | **FINE** | `test_bug_hunt.py::test_max3_id_cache_safety` |
| **2** | `earshot/locate.py:289` (`bases`) | Spatial baseline cache `bases` keyed by aircraft hex instead of track piece (re-testing the baseline bug). | **FINE** (fixed in 5a69dc0) | `test_bug_hunt.py::test_piece_baseline_key_isolation` |
| **3** | `earshot/runtime.py:78` (`StageCache`) | `digest = fingerprint({"signature": ..., "stage": label, "key": key})`. Keys could collide or produce false cache hits. | **FINE** | `test_bug_hunt.py::test_stage_cache_key_isolation` |
| **4** | `earshot/traffic.py:30-58` (`mark_formations`) | `parent = {s.hex: s.hex}` keyed by hex. Checks transitive grouping (A-B and B-C) and empty/single segment handling. | **FINE** | `test_bug_hunt.py::test_mark_formations_edge_cases` |
| **5** | `earshot/locate.py:303-307` (per-hex dedupe) | `if e[4] not in best or e[1] > best[e[4]][1]`. If contrast `z` could be `NaN`, Python float comparisons (`x > nan`) evaluate to `False`, corrupting deduplication. | **FINE** | `test_bug_hunt.py::test_prop_tests_finite_guarantee` |
| **6** | `earshot/locate.py:96-101` (`nearest_templates`) | `dist = (np.log(np.maximum(v, 20.0))[:, None] - ...`. Scalar float inputs raise `IndexError: invalid index to scalar variable`. | **BUG PROVEN & FIXED** | `test_bug_hunt.py::test_nearest_templates_scalar_and_array` |
| **7** | Entire codebase (`earshot/*.py`, `scripts/*.py`) | Functions or dataclasses using mutable default arguments (`[]`, `{}`) that mutate across invocations. | **FINE** (0 found) | `test_bug_hunt.py::test_no_mutable_defaults_ast` |
| **8** | `earshot/locate.py:289` vs `303-307` (piece semantics) | Multiple pieces of one aircraft: where are they evaluated separately vs merged? | **FINE** | `test_bug_hunt.py::test_dual_piece_semantics` |
| **9a** | `scripts/blind_time_search.py:75-76` (`tol`) | `hi = np.searchsorted(h, h + dt + tol)`. Default `side="left"` drops candidate flights that land exactly on the upper boundary $dt + \text{tol}$. | **BUG PROVEN & FIXED** | `test_bug_hunt.py::test_searchsorted_window_boundary` |
| **9b** | `earshot/locate.py:162` vs `284` (`inside` / `EDGE_S`) | `shortlist_proxy` hardcoded `(tau > 10) & (tau < dur - 10)` with strict `<` / `>`, while scoring uses `EDGE_S <= ... <= dur - EDGE_S`. | **MISMATCH FIXED** | `test_bug_hunt.py::test_shortlist_edge_consistency` |

---

## 2. Detailed Audit Notes per Suspect

### 1. `earshot/trackscore.py:27-38` (`_MAX3`)
* **Code:**
  ```python
  _MAX3 = {}
  def _max3(logpow):
      hit = _MAX3.get(id(logpow))
      if hit is None or hit[0] is not logpow:
          p = np.full((logpow.shape[0] + 4, logpow.shape[1]), -np.inf)
          p[2:-2] = logpow
          hit = (logpow, np.maximum(np.maximum(p[:-2], p[1:-1]), p[2:]))
          _MAX3.clear()
          _MAX3[id(logpow)] = hit
      return hit[1]
  ```
* **Audit:**
  - `hit = (logpow, max3_array)` holds a direct strong reference to `logpow`. While `hit` is inside `_MAX3`, Python's reference count cannot drop to zero; thus `logpow` cannot be garbage-collected and its memory address cannot be recycled for another object while cached.
  - In addition, `if hit is None or hit[0] is not logpow:` performs an exact object identity check (`is not`).
  - Whenever a new array arrives, `_MAX3.clear()` is called, keeping cache size bounded at $\le 1$.
* **Verdict:** Safe and correct.

---

### 2. `earshot/locate.py:289` (`bases`)
* **Code:**
  ```python
  key = (seg.hex, float(seg.t[0]))  # per track piece: pieces of one aircraft fly different paths
  zs, r, bases[key] = flight_zs(sp, logpow, tseg, O, start, bases.get(key))
  ```
* **Audit:**
  - Originally (before commit 5a69dc0), `key = seg.hex`. For circling aircraft or pattern flights split by ADS-B gaps, subsequent track pieces reused the first piece's 8-point spatial baseline, causing major score corruptions in Denver, LA, and Seattle.
  - Keying by `(seg.hex, float(seg.t[0]))` uniquely identifies each piece by its initial timestamp.
  - Furthermore, during local refinement (`earshot/locate.py:refine`), `bases` is reset to `None` at each iteration step (`bases = bases if i == 0 else None`), ensuring spatial baselines re-center as $(x, y)$ moves.
* **Verdict:** Safe and correct.

---

### 3. `earshot/runtime.py:78` (`StageCache` keys)
* **Code:**
  ```python
  digest = fingerprint({"signature": self.signature, "stage": label, "key": key})
  ```
* **Audit:**
  - `key=[int(c), int(k), ground]` explicitly separates different grid cells and starts.
  - In `locate.py`, `label` is formatted as `f"refine candidate {rank + 1}/{len(first)}"`. If candidate probe ordering changes between runs, the label changes and the cache is bypassed (miss). However, a cache miss is completely safe (re-evaluates without stale corruption), and within a single run, keys are strictly isolated.
* **Verdict:** Safe for correctness.

---

### 4. `earshot/traffic.py:30-58` (`mark_formations`)
* **Code:**
  ```python
  parent = {s.hex: s.hex for s in segs}
  def root(h):
      while parent[h] != h:
          h = parent[h]
      return h
  ```
* **Audit:**
  - Evaluates pairwise proximity across airborne flight segments. When median separation is $< 150$ m over $\ge 60$ s, segments are grouped into a union-find tree.
  - Edge cases tested: empty segment list (returns `[]`), single segment (sets `source = hex`), disjoint non-overlapping times (keeps distinct sources), and transitive formations (A near B, B near C). All resolve correctly without crashes.
* **Verdict:** Safe and correct.

---

### 5. `earshot/locate.py:303-307` (per-hex dedupe in `full_score`)
* **Code:**
  ```python
  best = {}
  for e in tested:
      if e[4] not in best or e[1] > best[e[4]][1]:
          best[e[4]] = e
  ```
* **Audit:**
  - In Python, if `e[1]` were `NaN`, `x > np.nan` evaluates to `False`. If the first piece had $z = \text{NaN}$, a subsequent piece with $z = 5.0$ would fail the `>` check and be dropped.
  - Investigation revealed lines 291-293:
    ```python
    if not np.isfinite(zs).any():
        continue
    zs = np.where(np.isfinite(zs), zs, -np.inf)
    z = float(zs.max())
    ```
  - Any track piece where `zs` is all-NaN is skipped (`continue`). Any partially finite `zs` replaces NaNs with `-np.inf`. Therefore `e[1]` is mathematically guaranteed to be finite.
* **Verdict:** Safe and correct.

---

### 6. `earshot/locate.py:96-101` (`nearest_templates`)
* **Code (Original):**
  ```python
  def nearest_templates(r, v, n=2):
      tv = np.log(np.array([t[0] for t in TEMPLATES]))
      td = np.log(np.array([t[1] for t in TEMPLATES]))
      dist = (np.log(np.maximum(v, 20.0))[:, None] - tv[None, :]) ** 2 + ...
      return np.argsort(dist, axis=1)[:, :n]
  ```
* **Audit & Bug:**
  - When passed scalar floats (e.g. `nearest_templates(1500.0, 65.0)`), indexing `v[:, None]` failed with `IndexError: invalid index to scalar variable`.
* **Fix Applied:**
  - Coerced inputs with `np.atleast_1d(np.asarray(..., float))`, returning `out[0]` for scalar inputs and 2D arrays for array inputs.
* **Verdict:** **BUG FIXED**.

---

### 7. Mutable Defaults Audit
* **Audit:**
  - Executed automated Python AST scanner across all modules in `earshot/*.py` and `scripts/*.py`.
  - Zero functions in the codebase declare mutable default arguments (`def f(x=[])` or `def f(x={})`).
  - Dataclasses in `earshot/config.py` correctly use `field(default_factory=...)` for nested configuration objects.
* **Verdict:** Clean.

---

### 8. Dual Piece Semantics: Baselines vs Scoring Evidence
* **Audit:**
  - Multiple pieces of one aircraft require dual treatment:
    1. **Acoustic contrast (`bases`):** Each track piece occupies a different spatial segment and needs its own baseline. Keyed by `(seg.hex, seg.t[0])`.
    2. **Likelihood scoring (`prop_evidence`):** To avoid counting the same aircraft multiple times (which caused false positives in early batches), only the piece with the highest contrast is credited into the likelihood product.
  - Confirmed that this dual semantic is consistently maintained across `prop_tests` and `full_score`.
* **Verdict:** Clean.

---

### 9. Time Window Boundaries & Off-by-Ones (`inside`, `tol`)
* **Bug 1: `scripts/blind_time_search.py:75-76` (`tol`)**:
  - `hi = np.searchsorted(h, h + dt + tol)` used default `side="left"`.
  - When a candidate flyby pair occurred at the exact upper tolerance boundary ($h_B - h_A = dt + \text{tol}$), `range(lo, hi)` excluded `hi`, silently discarding the candidate.
  - **Fix Applied:** Changed to `hi = np.searchsorted(h, h + dt + tol, side="right")`.
* **Bug 2: `earshot/locate.py:162` (`inside` vs `EDGE_S`)**:
  - `shortlist_proxy` hardcoded `(tau > 10) & (tau < dur - 10)` with strict inequality, whereas `prop_tests` (line 284) used `EDGE_S <= ... <= dur - EDGE_S` (with `EDGE_S = 10.0`).
  - An aircraft heard at exactly 10.0 s was excluded from the shortlist proxy but scored in the full score.
  - **Fix Applied:** Changed to `inside = (tau >= EDGE_S) & (tau <= dur - EDGE_S)`.
* **Verdict:** **BUGS FIXED**.

---

## 3. Test Verification
All 10 unit tests in `tests/test_bug_hunt.py` verify every finding and regression boundary, running as part of the test suite.
