# Build 1132 and experimental TP3 results

## Hybrid reference

Use `python3 runtime/plan.py front 192.0.2.1 --build 1132` from the repository root. Repeat for the hub and peer using the matching USB4 addresses in [SETUP.md](../SETUP.md). The planner prints the measured configuration and expected binary hashes for prepared installations. It does not build the custom HIP engine. The original executables, weight conversion tools and server are not included.

The first M5 runs 11 front layers with 4,096-row batches. The EVO and second M5 split the other 29 layers. The workers reuse weight storage between prefill and decode. The HIP kernels share FP8 scale metadata within a wave, use bounded offsets and reduce gate and down projections in two tiles using 64 KiB of shared memory. The final prefill transfers are chained in groups of 1,024 rows. The native FP8 and MXFP4 weights are unchanged. The planner adds SPAN1034 and FAST1083, FAST1087, FAST1093, FAST1097, FAST1101 and FAST1112 to the 994 environment. These switches require the matching engine.

Cold retrieval with repeated filler and a fresh prefix took 245.12 seconds for 262,066 tokens at 1,069.12 tokens/s. The 75,785-token Python input reached 932.80 tokens/s. The short coding tests generated 256 tokens each, averaging 39.55 solo, 48.32 across two and 50.57 across three through the last finish. All 16 coding outputs and eight sampled Python hashes matched. Trial 1158 reached 940.18 on Python but delivered 39.30 solo and 49.80 across three.

## Separate cached TP3 measurements

The experimental engine distributes projection rows across all three GPUs for layers 2–39. The short decode benchmarks use cached prefixes of 1,024 or 3,072 tokens and exclude HTTP, prefill and first output. These targets use a different weight layout from the hybrid reference.

| Trial | Measurement | Tokens | Seconds, rounded | Tokens/s |
| --- | --- | ---: | ---: | ---: |
| 1220 | Fastest individual solo prompt | 95 | 2.086 | 45.54 |
| 1220 | Pooled solo, three prompts | 285 | 6.683 | 42.64 |
| 1231 | Total while three streams remained active | 560 | 8.858 | 63.22 |
| 1231 | Same test through last finish | 570 | 9.195 | 61.99 |

The three-stream numbers combine both request orders. The best pooled result through finish was 62.18 in trial 1225. With near-limit cached histories trial 1233 delivered 38.08 solo and 47.99 through finish. Prompt content and speculative acceptance affect rates.

## Reusing the workers

In trials 1239 and 1249, two prompts each added 2,048 tokens before three requests resumed generation. The interval between the last completed decode window and the next completed window fell from 35.62 to 21.53 seconds. This includes verification, transfers and switching back to decode. It excludes initial loading and HTTP.

All six processes stayed alive. The controller reused KV checkpoints and overlapped expert reloading with verification. The second prefill read each rank’s assigned FP8 rows and block scales directly. All 921 slice digests matched the original loader and the 64 generated token IDs matched the reference. This was a fixed test sequence. The 351.05 tokens/s measured in its two middle paired blocks is a separate workload from cold retrieval. The planner does not launch this experiment.

## Experimental prefix routing

Trial 1251 opened three persistent catalogs and verified eight distinct checkpoints on all three ranks. Three simultaneous HTTP clients each requested 32 greedy tokens. Two prompts had 16 new tokens after their saved histories. The third matched a 3,072-token checkpoint exactly.

| Available history for client 3 | First streamed chunk for client 3 | All clients finished |
| --- | ---: | ---: |
| 2,048 tokens, replay remaining 1,024 through decoder | 22.25 s | 22.96 s |
| 3,072 tokens, reuse saved scores | 0.62 s | 2.63 s |
| Repeat with same full match | 0.76 s | 2.73 s |

All 96 output token IDs matched in each comparison. The gain comes from avoiding replay for one client. These timings exclude startup and catalog verification and do not measure raw decode speed.

Trial 1252 edited two 3,072-token prompts after their first 1,024 tokens. The router rejected the longer stale matches and selected the correct shorter histories. The three workers processed four paired 512-token blocks instead of six. All four sets of output scores and all 64 generated token IDs across three streams matched the cold pass. Both passes used the same captured front-layer activations. The four middle cold blocks averaged 346.81 tokens/s. These tests used an experimental TP3 runtime separate from the build 1132 planner.
