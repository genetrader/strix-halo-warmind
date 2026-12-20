# Trial 1466 ? direct TP3 weight loading

Keep [1132 cold prefill and the 1459 KV handoff](hybrid-1459.md). Apply [the 1462 long-context draft setting](trial-1462.md) to the decoder. In the transition to decode, replace the calibration owner with [direct_owner.cpp](hip/direct_owner.cpp). Follow [the direct loader guide](direct-owner.md) for file layout, build and IPC. Start it concurrently with conversion of the two cache checkpoints after stopping the prefill workers. Start the decoder only after both the manifests and converted checkpoints are ready.

The earlier owner ran two calibration prompts through multiple TP3 windows to populate GPU allocations. The direct owner loads the same expert rows without running those prompts. Keep the calibration path when testing TP3 prefill itself. The decode stage still verifies every speculative token.

| Elapsed from end of cold stage | 1462 | 1466 |
|---|---:|---:|
| Decoder dispatch | 103.72 s | 60.41 s |
| First matching retrieval token | 140.87 s | 101.96 s |
| All three retrievals finished | 151.67 s | 112.70 s |

The direct load took 53.61 seconds. The slowest rank spent 52.25 seconds loading its matrices. Both converted checkpoints were ready by 19.89 seconds. The decoder incurred no extra wait for that transfer. Dispatch still left about 41.55 seconds before the first retrieval token. The next experiment should separate decoder initialization, draft staging and cache replay. Avoid attributing the full time savings to a single code change without repeated paired measurements.

| Tokens/s, one complete run | 1462 | 1466 |
|---|---:|---:|
| Cold prefill, 262,066 tokens, zero reuse | 1,066.86 | 1,073.61 |
| Short active solo | 50.70 | 49.96 |
| Short active three combined | 71.07 | 70.79 |
| Near 262K active solo | 39.74 | 38.59 |
| Near 262K active three combined | 57.77 | 59.28 |
| Short solo including startup and drain | 46.98 | 43.95 |
| Short three including startup and drain | 61.08 | 63.19 |
| Near 262K solo including replay and drain | 16.96 | 16.76 |
| Near 262K three including replay and drain | 26.69 | 26.86 |

The decode wall rates start after decoder setup. The cold request was a separate measurement. Do not add the throughput numbers or combine peaks across trials. The direct loader starts after prefill and cannot explain the small change in prompt rate. The goals remain 1,500 prefill, 50 solo and 75 combined tokens/s.

All 1,740 output token IDs matched across 21 responses. All 342 matrices passed the dimension and count checks. The three ranks agreed on target checks. All 4,292 accepted position records matched trial 1459 by position, hidden hash, top token and score. These checks cover this suite only.

The experiment used the existing lab controller and engine archives. The published source is for development. A complete launch from a new checkout is still unverified.
