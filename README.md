[![Three Strix Halo nodes. Trial 1701 cold prefill 1072.12 tok/s, short active 47.60 solo and 75.74 combined. Trial 1704 cached short 53.10 and 72.12.](assets/warmind-1701.png)](runtime/trial-1701.md)

# Warmind 1214 on three Strix Halo machines

**[Joshua Cartu (jcartu)](https://huggingface.co/jcartu/WARMIND-1214)** published WARMIND-1214, built on [DeepSeek V4.1 Flash 1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214). Our GPU work builds on [hyukudan and the Strix Halo Engine Lab contributors](https://github.com/hyukudan/strix-halo-engine-lab). [Full credits, research influences and licenses](CREDITS.md).

Two 128 GB BOSGAME M5s connect to a 128 GB GMKtec EVO X2 over USB4. Build 1132 splits prompt processing between the front M5 and the downstream pair. All three machines then run the TP3 decoder with native mixed-precision weights, a staged expert router and batched causal attention.

## Current recipe

[**Hybrid setup, timing and limitations**](runtime/trial-1701.md) · [Downloads and setup](SETUP.md) · [Benchmark data](runtime/results-1701.json) · [Rolling checkpoint selection](runtime/rolling.py)

**General chat uses build 1132.** The original 1132 benchmarks reached 1,069.12 tok/s cold prefill and 39.55 solo / 50.57 three combined on separate coding tests. Our deployment 1705 uses this engine for ordinary chat. **The faster experimental path switches to TP3 decode using verified checkpoints.** A new user still needs the native engine and orchestration. The benchmark runner cannot take arbitrary chat prompts directly into TP3.

| Tokens per second | 1701 fresh | 1704 cached |
|---|---:|---:|
| Cold prefill, 262,066 tokens | 1,072.12 | Skipped |
| Short solo | 47.60 | 53.10 |
| Short three combined | 75.74 | 72.12 |
| Near 262K solo | 42.41 | 41.14 |
| Near 262K three combined | 63.01 | 63.61 |

Both runs matched 1,740 output IDs and 6,666 checked positions each. Active decode excludes setup, suffix replay and drain. The first TP3 retrieval token arrived 48.49 seconds after cold processing ended in 1701. Trial 1704 admitted two saved conversations while the first request was active.

## Earlier hybrid results

**[Trial 1488](runtime/trial-1488.md) processed 262,066 uncached tokens in 244.01 seconds at 1,074.00 tokens/s.** The decoder used the new checkpoints. [Trial 1487](runtime/trial-1487.md) reopened saved checkpoints with the same decoder. Each row below reports active output tokens/s. Three-stream values are aggregate.

| Decode workload | 1488 fresh run | 1487 cached run |
|---|---:|---:|
| Short solo | 36.95 | 53.54 |
| Short three combined | 74.78 | 75.33 |
| Near 262K solo | 33.71 | 39.74 |
| Near 262K three combined | 62.66 | 61.68 |

The 50 solo and 75 combined goals cleared on the short cached run only. The fresh run showed longer controller delays on solo requests. Including suffix replay and drain, near-262K requests in trial 1488 averaged **15.27 solo and 28.79 combined** after setup. Each suite matched 1,740 generated token IDs and 4,292 accepted-position records. [Measurement details](runtime/trial-1488.md) · [Raw counts and times](runtime/results-1488.json) · [Earlier hybrid baseline](runtime/hybrid-1459.md).

**[Trial 1470 · persistent cache restart](runtime/reopen.md)** reused up to 262,017 tokens across worker restarts. All 1,740 output IDs matched. The cold prefill stage was skipped. [Draft replay and startup measurements](runtime/trial-1468.md) compare decoder startup options.

**[Trial 1466 · faster handoff](runtime/trial-1466.md)** reduced the delay between cold prefill and the first correct TP3 retrieval token from **140.87 to 101.96 seconds**. Cold prefill measured 1,073.61 tokens/s, active short solo and combined decode 49.96 / 70.79, and near-262K solo and combined 38.59 / 59.28. See the [direct loader](runtime/direct-owner.md) and [DSpark helper and vocabulary](runtime/helper.md).

**[Trial 1462](runtime/trial-1462.md)** widened speculative verification at long context. Active long-context decode reached **39.74 solo / 57.77 combined**. The same requests including replay and drain measured **16.96 / 26.69**. [Prepare the weights and draft](runtime/preparation.md) or review the [missing runtime components](runtime/hip/README.md#remaining-dependencies) before attempting a build.

**[Trial 1459 · overlapped USB4 handoff](runtime/hybrid-1459.md).** Sending changed rows cut cache payload by **98.9%** for a checkpoint with a verified common base. All three machines reconstructed identical bytes. The later checkpoint took 0.875 seconds to transfer, versus 2.266 seconds in [trial 1454](runtime/hybrid-1454.md). The first matching TP3 token arrived 137.27 seconds after the cold stage ended, including engine setup.

**[Hybrid recipe and timing breakdown](runtime/hybrid-1459.md) · [HIP source](runtime/hip/README.md) · [Weight preparation](runtime/preparation.md) · [Setup and downloads](SETUP.md) · [Agent prompt](SETUP.md#agent-prompt)**

> **Reproduction status.** This is a development package. It includes selected HIP sources, native FP8 and MXFP4 preparation, DSpark conversion, sparse view and Engram builders, prefill partitions and a TP3 shard writer, KV utilities, setup checks and benchmarks. A fresh clone still needs additional runtime components to serve the model. See the [remaining dependencies](runtime/hip/README.md#remaining-dependencies) before downloading weights.

**[Continuous batching and streaming](runtime/streaming.md)** · Trial 1475 reused 182 of 183 suffix tokens on a returning request while two other streams continued. Includes a loopback adapter and CPU tests. GPU use requires a bound TP3 worker.

**Verified on an M5** · 38 offline tests passed on Linux. The four HIP translation units compiled with ROCm 7.2.4 against the lab engine headers. The [native converter](runtime/hybrid-1454.md#offline-expert-preparation) reproduced the original layer 20 gate, up and down files by SHA-256.

## Earlier single-engine baselines

Build 1132 is the prefill reference and the newest build supported by the public role planner. The decode numbers here use a different timing window from trial 1454.

| Hybrid build | Cold retrieval, 262,066 tokens | Cold Python, 75,785 tokens | Solo coding | Three streams through finish |
| --- | ---: | ---: | ---: | ---: |
| [994](runtime/prefill.md#trial-994) | 1,041.75 | 903.60 | 39.56 | 50.40 |
| [1132](runtime/results-1132.md) | **1,069.12** | **932.80** | **39.55** | **50.57** |

**Earlier separate TP3 experiments** reached 45.54 tokens/s on one short cached prompt, 42.64 pooled across three solo prompts and 63.22 total while three streams were active. These numbers come from different tests and cannot be combined with the hybrid prefill peak. [Measurement details and handoff timings](runtime/results-1132.md)

[Trial 1269 experimental recipe](runtime/tp3-1269.md) covers the eight GPU launch overrides and live KV reuse that cut median completion time for six matching requests from 1.893 to 1.167 seconds.

## Hardware and data flow

Three 128 GB AMD Strix Halo systems each share memory between CPU and GPU. Each machine must fit its assigned weights, cache and workspace locally. The tested setup used a 2 TB NVMe drive per node.

```text
BOSGAME M5                  GMKtec EVO X2                 BOSGAME M5
front stage  <---- USB4 ---->  hub + worker  <---- USB4 ---->  second worker
layers 0–10                     └────── layers 11–39 split across GPUs ──────┘
```

1. Connect each M5 directly to a separate USB4 port on the EVO. Keep a separate management network. This layout requires two working host-to-host links. The test path did not use a direct M5-to-M5 connection.
2. On Linux, inspect `ip -br link` and `ip -br address`. Verify routes to each peer with `ip route get "$PEER"`. Use each peer’s USB4 address and confirm the intended interface. Measure throughput both ways with `iperf3` on an idle cluster. Cable ratings alone do not establish negotiated speed or TCP performance.
3. Match the engine, weights and draft helper across nodes. Check the [runtime manifest and argument generator](runtime/README.md) before launching. Verify memory headroom and that both worker links carry traffic while processing a request.
4. Enable one 262,144-token context for the long retrieval test. Reserve space for the response and chat template. Test short requests first. Trial 1454 also tested three concurrent coding prompts near the limit using a shared cached prefix.

## Earlier engine recipe · trial 933

The main checkpoint was [Warmind 1214](https://huggingface.co/jcartu/WARMIND-1214), a modified DeepSeek V4.1 Flash model. Native mixed precision here means FP8 E4M3 for many dense projections, MXFP4 with block scales for routed experts and a BF16 output head. The runtime uses 8-bit activations in some paths. It keeps the original expert codes and scales when rearranging data for the GPU. DSpark proposes five tokens per step for target verification.

| Component | Tested configuration |
| --- | --- |
| Front stage | 11 layers, eligible 4,096-token prefill blocks, one-chunk expert prefetch, 512-byte padding |
| Downstream workers | 29 layers, separate prefill and decode layouts, masked gate loads, eight-batch expert scheduling, one-chunk gate prefetch, parallel down reduction, 256-byte row padding |
| USB4 transport | 512 KiB peer forwarding chunks, dedicated forwarding thread on EVO, 2,500 µs spin setting |
| Downstream decode | Staged transfers, 27 KiB exchanges and local recomputation |

These settings describe custom engine code. Generic model servers may have no equivalent switches. The front and downstream stages form a hybrid pipeline. A separate three-way tensor parallel experiment appears below.

## Run the measurements

Use Python 3.10 or later with the standard library. Set `CHAT_URL` to the full chat completions endpoint of a trusted test server and `MODEL_ID` to its served model name. This client expects an endpoint that needs no credentials. The server must report cached token counts and expose `strix.prefill_ms` for cold tests. Use compatible streaming events with usage and a final `[DONE]` marker.

Start with an empty cache namespace for each cold workload. Keep prompt reuse disabled for the short decode requests. The original decode runs enabled the custom engine’s `slab-bench` mode. The client cannot set this server-side option. Use the same model and launch configuration throughout.

```bash
python3 bench.py python --endpoint "$CHAT_URL" --model "$MODEL_ID" --corpus public-source.txt
python3 bench.py decode --endpoint "$CHAT_URL" --model "$MODEL_ID"
python3 bench.py retrieval --endpoint "$CHAT_URL" --model "$MODEL_ID"
python3 bench.py decode --endpoint "$CHAT_URL" --model "$MODEL_ID"
```

- **Python** sends the first 320,000 characters of your corpus to the endpoint. Use public text only. The reference assembled Python standard library files in filename order, skipping names starting with an underscore and prepending a newline, `### filename` and another newline per file. Library versions can change the result. Save the prompt digest and input count with your measurements.
- **Retrieval** asks for an early code after a long repeated phrase. The reference took 254.75 seconds to prefill 262,066 uncached tokens. Both cold tests require the expected answer and calculate tokens/s from server prefill time. They exclude model startup, generation and client overhead. A false `reference_length` flags a different token count.
- **Decode** runs three individual Python tasks, then the first two together, then all three together. Each response must use 256 generated tokens at temperature zero. The client compares concurrent reasoning and answer hashes with the corresponding solo hashes. Compare the three hashes across runs as well. Matching outputs test consistency on these cases, without establishing general coding quality.

For each simultaneous group, divide 255 times the number of requests by the seconds from the earliest first output event through the latest last event. This estimate includes the time slower streams take to finish. It excludes time to first output. Stream events can contain several tokens. Solo speed is the arithmetic mean of the three solo rates.

| Decode pass | Solo | Two combined | Three combined |
| --- | ---: | ---: | ---: |
| Before cold retrieval | 39.60 | 48.46 | 50.61 |
| After cold retrieval | 39.60 | 48.85 | 50.35 |
| Mean from unrounded rates | **39.60** | **48.65** | **50.48** |

## Cache and scheduling checks

Three follow-ups with different suffixes reused 261,633 prompt tokens each before and after a worker restart. The restart loaded the baseline serving build on the same powered-on machines. The three answers matched across builds. This demonstrates reuse for an unchanged prefix across that restart. It leaves power-cycle recovery and edits early in the prompt untested.

In a separate staggered test, two 256-token requests remained active while a 64-token request finished and a new 96-token request entered. The replacement began streaming 0.921 seconds after submission. All four outputs matched the equivalent solo runs. Overlapping streams show admission during generation. They do not establish that every GPU operation ran as a fused batch.

## Why the fastest numbers belong to different tests

| Experiment | Solo | Three combined through final output | Three while all active |
| --- | ---: | ---: | ---: |
| 933 hybrid, streaming client | 39.60 | 50.48 | — |
| 941 hybrid, direct lane exchange | 39.97 | 51.01 | — |
| 959 TP3, short cached histories | 28.65 | 52.94 | 54.55 |
| 959 TP3, near 256K cached histories | 26.46 | 38.36 | 41.44 |

Trial 941 averaged two rounds of a decode-only comparison. Trial 959 measured the internal scheduler, excluding HTTP and prefill. The “all active” column ends when the first stream finishes. Trial 964 below tests the same 941 binaries with direct lane exchange enabled across the full workload sequence. For a fair comparison, publish both prompt lengths, cache hits, full-group duration, engine revision and correctness checks alongside throughput.


## Follow-up test with the faster decode variant

Trial 964 used the three binaries from 941 with direct lane exchange active, the same hybrid split and a different order of filler words for a cold retrieval prompt. It matched all 16 coding output hashes and all eight sampled Python hashes. Each of three follow-ups reused 261,633 tokens.

| Measurement in tokens/s | 933 | 964 |
| --- | ---: | ---: |
| Cold retrieval, 262,066 tokens | 1,028.72 | 1,027.35 |
| Cold Python, 75,785 tokens | 888.48 | 881.17 |
| Solo decode, mean | 39.60 | 39.60 |
| Two streams, total | 48.65 | 48.28 |
| Three streams, total | 50.48 | 50.17 |

The 964 three-stream passes reached 50.05 and 50.29 before and after retrieval. The faster 51.01 from the shorter 941 experiment did not repeat here. Trial 933 was the reference at that stage. These short comparisons cannot resolve differences smaller than ordinary run-to-run variation.

[Pipeline timing measurements](runtime/prefill.md) show where the remaining prefill time goes. A 1,500-token/s pipeline needs both stages to stay below 683 ms per 1,024 tokens on average. During retrieval the front alone used 937 ms and downstream compute including peer waits used 804 ms in trial 964. Even removing receive and forwarding time leaves both stages above budget.

[Trials 990 and 991](runtime/prefill.md#reusing-repeated-queries-and-worker-memory) reached 895.64 and 895.63 tokens/s on cold Python. Trial 991 averaged 39.64 tokens/s solo and delivered 50.42 across three coding streams. Trial 933 was the long-context reference for that comparison. The targets are 1,500 tokens/s cold prefill, 50 solo and 75 across three streams at native mixed weight precision.

[Long-context validation and transfer buffers](runtime/prefill.md#long-context-validation-and-transfer-buffers) covers the wider build at 1,029.73 tokens/s cold retrieval with persistent cache reuse, plus a separate front-end change that reached 903.13 tokens/s on cold Python. For the two-engine handoff use the [trial 1454 notes](runtime/hybrid-1454.md).
