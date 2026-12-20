# Trial 1488 · cold prefill through TP3 decode

[Model and engine credits](../CREDITS.md) · [Raw counts and seconds](results-1488.json) · [Decoder implementation](hip/shared1487-1149.hip) · [Earlier cached run](trial-1487.md)

The same three machines completed all phases in one suite. Prefill, retrieval, short prompts and long coding prompts are separate measurements. The fastest numbers from different runs cannot be combined into one observed request.

## New checkpoints

Build 1132 processed 262,066 tokens with zero cache hits in 244.009 seconds, or **1,074.00 input tokens/s**. The cold retrieval answer matched the reference. M5-3 processed layers 0–10 and the EVO X2 and M5-2 shared layers 11–39. All ranks then switched to the TP3 decoder from trial 1487.

The bridge reconstructed checkpoints at 261,633 and 262,017 tokens. The transfers sent 3,197,292 and 3,678,828 bytes. Both checkpoints matched the reference metadata and hashes. They were ready 14.485 seconds after the cold stage ended, before the decoder needed them. Owner loading took 57.656 seconds and overlapped the conversion. The first matching TP3 retrieval token arrived **103.15 seconds after the cold stage**. That separate setup cost is excluded from the output rates.

## Output tokens per second

| Workload | Active 1488 | With replay and drain 1488 | Active 1487 | With replay and drain 1487 |
|---|---:|---:|---:|---:|
| Short solo | 36.95 | 32.23 | 53.54 | 49.48 |
| Short three combined | 74.78 | 62.02 | 75.33 | 67.21 |
| Near 262K solo | 33.71 | 15.27 | 39.74 | 17.46 |
| Near 262K three combined | 62.66 | 28.79 | 61.68 | 27.55 |

Each request generated 96 tokens. Active time starts once every stream has emitted output and ends with the first completion. Request time includes suffix replay through the last completion, after worker setup. Divide total tokens by total seconds across repetitions. Three-stream throughput is the sum across clients. The short solo runs used two 17,408-token prefixes. The short concurrent mix added a 1,024-token control, which measured 32.62 active and 31.24 with replay and drain on its own. The long prompts had 261,815–261,817 tokens. Each suite matched the reference on all 21 responses, 1,740 output IDs and 4,292 accepted-position records.

The short solo result did not repeat the cached run. In trial 1488, the controller averaged 155.81 ms per short solo window, versus 112.57 ms for the longest measured worker interval per window. In nine of 33 windows the difference exceeded 50 ms. Those delays are included. The intervals have different boundaries, so the comparison cannot isolate network time or establish a cause.

## What needs to improve

Across 62 full 4,096-token blocks, front compute averaged 3,610.53 ms and downstream busy time averaged 3,427.14 ms. Exposed transfer averaged 77.13 ms downstream. The phases overlap. Holding the remaining 17.85 seconds fixed, 1,500 input tokens/s would require about 2,530 ms per block. That implies cuts of about 30% at the front and 26% downstream. Long-context decode targets remain 50 solo and 75 combined.

## Reproduction and reporting

Use the [setup guide](../SETUP.md), [hybrid sequence](hybrid-1459.md), [direct loader](direct-owner.md) and [decoder settings](trial-1487.md). The public checkout still needs the matching engine tree and the three-rank controller. The measured results are from the lab cluster.

To refresh the graphic from the published measurement data, run the following from the repository root with Python, Chrome and the Playwright Python package installed.

~~~sh
python assets/render_benchmark.py
~~~

When changing the headline benchmark, update the counts, trial link, README table, GitHub About description and chart together. Retain the measurement boundaries and contributor credits.
