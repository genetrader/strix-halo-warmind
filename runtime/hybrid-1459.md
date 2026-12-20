# Trial 1459 · Overlap the cache handoff with TP3 startup

[Source components](hip/README.md) · [Base recipe and native expert preparation](hybrid-1454.md) · [Raw timing inputs](results-1459.json) · [Overlap adapter](overlap.py)

This run retains the Warmind 1214 native mixed-precision layout, build 1132 prefill, TP3 owners and DSpark decoder from trial 1454. It folds incremental cache transfer into the same suite. The two cached positions are converted sequentially in one background thread while the main thread loads and calibrates TP3.

## Measurements on three 128 GB Strix Halo systems

| Measurement, tokens/s | 1454 | 1459 |
|---|---:|---:|
| Cold prefill, 262,066 tokens | 1,066.61 | 1,067.54 |
| Short solo, active | 50.74 | 50.94 |
| Short three, active aggregate | 67.72 | 70.99 |
| Near 262K solo, active | 37.80 | 38.14 |
| Near 262K three, active aggregate | 57.31 | 57.39 |
| Short solo, request wall | 46.96 | 47.51 |
| Short three, request wall aggregate | 60.87 | 63.31 |
| Near 262K solo, request wall | 16.58 | 16.96 |
| Near 262K three, request wall aggregate | 26.84 | 26.84 |

Measured once per suite. The differences include run-to-run variation. The scheduling change directly targets handoff time. These measurements cannot isolate a decode speedup caused by that change.

Cold prefill used zero cached tokens in 245.487 seconds. The transfer then used the previously verified common 261,632-token cache base on each rank. A new, unrelated prompt will need a base created or transferred. The three retrieval results, nine coding outputs and nine shorter controls matched all 1,740 reference token IDs. This tests output consistency on the benchmark cases.

Active decode counts tokens emitted after the first common output window through the first request finishing. Request wall counts all 96 output tokens per coding response including suffix processing and final drain. Neither decode measure includes cold prefill or engine startup. See [prompt lengths and repetition details](hybrid-1454.md#timings). Concurrent rates sum all three streams.

## Time to output

| Event after cold stage | Elapsed seconds |
|---|---:|
| Prefill workers stopped, overlap started | 3.67 |
| Earlier checkpoint verified | 9.03 |
| Both checkpoints verified | 13.70 |
| TP3 retrieval dispatch | 100.39 |
| First matching retrieval token | 137.27 |
| All three retrieval answers finished | 148.09 |

The cache conversions completed before the decoder needed them, with zero measurable wait at the join. Owner loading and calibration took 82.54 seconds within that timeline. The entire test suite took 551.76 seconds before restoring the normal service, compared with 563.66 seconds in trial 1454. There was no continuous client connection spanning both engines.

## Implementation guide

1. Follow the [original prefill and checkpoint sequence](hybrid-1454.md#execution-order). Preserve the early and late slots after the workers stop. Use the trusted base on all ranks only when its digest matches.
2. Supply three callbacks to [overlap.py](overlap.py). The conversion callback must validate all three ranks and return a Prefix. The owner context manager must keep weights alive through dispatch. The dispatch callback receives the selected checkpoint and remaining token IDs for each request. The included implementation is a portable extraction of the orchestration pattern. It requires the runtime adapters listed in the [build notes](hip/README.md#remaining-dependencies).
3. For each side, call the [row transform](kv_bridge.py) with restore=False. Verify the immutable history before sending changed rows. Use restore=True with the same base at the receiver. Validate the full hash, token digest, draft and front state before accepting the reconstructed snapshot. On missing or inconsistent state, fall back to full transfer or cold prefill.
4. For the later checkpoint the aggregate payload was 3,678,828 bytes versus 331,765,356 bytes with full partitions in trial 1454. This 98.9% reduction applies to that checkpoint. USB4 exchange measured 0.875 s versus 2.266 s. It does not describe the entire workload or a change in link speed.
5. Run the offline checks from the repository root with **python3 -m unittest discover**. Run the model regression with the same three prompts and two three-stream orders before comparing a new implementation.

## Where to optimize

Both direct USB4 links negotiated two 10 Gb/s lanes each way. During the long coding tests the busiest direction averaged 0.67 Gb/s solo and 0.97 Gb/s with three streams, across 12 and 17 half-second samples respectively. Short bursts and synchronization stalls can be hidden by those averages. No faster-link A/B result is claimed.

Across 62 full prefill blocks the front averaged 3,631 ms per 4,096 tokens and downstream work 3,440 ms. Exposed downstream transfer averaged 76.5 ms. At 1,500 tokens/s each pipeline stage has about 2,731 ms per block before startup and drain. Profile front compute and downstream kernels as well as communication. Retain native precision, matched output checks and separate request-wall measurements while pursuing 50 solo and 75 aggregate decode tokens/s.
