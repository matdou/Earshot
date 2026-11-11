# Search performance pilot

On the local machine, a deterministic five-minute synthetic spectrogram with two flights and seven candidate positions/times took a median 0.528 seconds before frequency batching and 0.104 seconds after (three runs each): about 5.1x faster. Candidate scores and winner were identical. Profiles and raw measurements are in before/ and after/.

An offline CLI pilot (8 km box, 20-second start window, one refinement) measured:

| Search | Cold wall seconds | Cached wall seconds |
| --- | ---: | ---: |
| Track-before-detect | 1.677 | 0.867 |
| Event-pair search | 3.261 | 0.839 |

CLI times include interpreter startup and imports. Cached stage execution itself took about 0.03 seconds. These are small synthetic measurements; they do not establish a 5x speedup for the historical 17-minute full-day search. No real-world accuracy improvement is claimed.

Reproduce with a fresh output directory:

```sh
python scripts/history/benchmark_search.py --out data/performance/new-run --search
```

Validation: 40 tests pass, including scalar/batched numerical equivalence, candidate-batch equivalence, interruption/resume in both search CLIs, cached/uncached outputs, input/parameter/code invalidation, corrupt caches, pipeline cache reuse, failed downloads, and split archive extraction. The GitHub release manifest format was checked against 2025-07-15; no multi-GB archive was downloaded for this pilot.

After these measurements the target branch independently added vectorized scoring and a new shortlist. The merge retains its frequency-neighborhood cache and shortlist, adding bounded frequency batches and resumable stages. The 5.1x comparison is against starting commit 472b5c3, not the subsequently advanced target branch.
