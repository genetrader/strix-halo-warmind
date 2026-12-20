# Trial 1487 · six-row causal attention

The TP3 decoder now processes a speculative window in one attention launch sequence per request and layer. The target still verifies every proposed token. This benchmark started from saved prefixes on three 128 GB Strix Halo machines connected by USB4. It did not run cold prefill.

## Measured output tokens per second

| Workload | Trial 1485 active | Trial 1487 active | Trial 1487 including replay and drain |
|---|---:|---:|---:|
| Short solo, two 17,408-token prefixes | 51.42 | **53.54** | 49.48 |
| Short three combined | 71.24 | **75.33** | 67.21 |
| Near 262K solo | 40.17 | **39.74** | 17.46 |
| Near 262K three combined | 59.91 | **61.68** | 27.55 |

Each request generated 96 tokens. Active speed counts tokens after every stream has produced output, through the first completion. The last column starts at request submission with loaded workers. It includes suffix processing and the time for the last stream to finish. Three-stream values are totals. These are single-suite observations, not guarantees.

The short concurrent mix used both 17,408-token checkpoints and one 1,024-token control, in two different orders. The separate 1,024-token solo control reached 38.38 active and 36.86 wall. The longer coding prompts contained 261,815–261,817 tokens and shared a 261,633-token prefix. Two concurrent runs produced 538 tokens over 8.72 active seconds and 576 over 20.91 seconds including replay and drain. The three solo requests produced 285 tokens over 7.17 active seconds and 288 over 16.50 seconds including replay and drain.

The longer solo run won 41 of 63 matched windows but lost on mean throughput. One controller interval lasted 397 ms while each worker reported about 104 ms. We retained the full interval. The longer concurrent run won 29 of 40 windows. Median savings per matched window were 3.93 ms solo and 10.59 ms concurrent.

## Reproduce the decoder change

1. Follow [preparation](preparation.md) and [the HIP build instructions](hip/README.md). The public source still requires matching engine dependencies and a worker controller. The original decoder is available in [the previous revision](https://github.com/genetrader/strix-halo-warmind/tree/637e076cad3548c9dda4b024745414a5f803dacb/runtime/hip).
2. Use [shared1487-1149.hip](hip/shared1487-1149.hip) on all three ranks. Keep the same native weights, DSpark helper, direct loader, six-row verification limit and [long-context confidence threshold](trial-1462.md). Leave STRIX_DS41_ROUTER_FAST unset. Trial 1485 already used the engine's staged exact decode router in place of the prefill router.
3. In the new attention path, allocate scratch for six rows. Use only the valid row count for each lane. Pass the K/V input, normalization weights and output ring to the causal attention kernel so it writes each new cache entry while computing attention. The decoder preserves separate writes in the modes that insert earlier.
4. [Reopen verified checkpoints](reopen.md) before running the same prompts against each build. Keep warmup, worker loading and cold prefill separate from active output. The owner load took 162.82 seconds in this run during a storage slowdown.

A standalone GPU check covered 48 shapes across 16 and 24 heads, one to six rows, zero or 512 indexed entries, ring wrap and a near-262K position. Separate row calls, batched calls and folded writes agreed byte for byte on outputs, quantized buffers and ring contents. The lab cluster then matched 1,740 generated IDs across 21 responses and 4,292 accepted-position records including hidden hashes and greedy results. The exported source uses configurable network addresses. A complete deployment from a fresh public clone remains unverified.
