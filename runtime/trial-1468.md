# Trial 1468 and draft replay

The recommended benchmark candidate remains [1466](trial-1466.md). Trial 1468 kept the same target, long-context proposal threshold and direct loader. It started the EVO draft task alongside the decoder's first target window, **after** expert loading. The draft task verified the DSpark file hash and synchronized before first use.

| Timing | 1466 | 1468 |
|---|---:|---:|
| Draft file read and verification | 8.40 s | 8.50 s |
| GPU drafter construction | 8.44 s | 25.26 s |
| Dispatch to end of first window | 39.69 s | 40.06 s |
| Cold stage end to first matching retrieval token | 101.96 s | 100.08 s |

The task finished just before first use. Waiting for it took 0.04 ms, but one 1.32 GB upload expanded from 4.96 to 20.15 seconds. The first window was slightly slower overall. Earlier dispatch accounts for the small improvement in total delay. This single run does not justify enabling asynchronous initialization by default.

Trial 1468 measured 1,066.30 tokens/s cold prefill, 51.92 solo and 70.39 combined short active decode, and 39.66 solo and 58.57 combined near 262K. All 1,740 output IDs and 4,292 aligned position records matched the reference. These rates come from distinct requests in the same run.

## Where to spend the next decode trial

We used TP3 worker traces for the decode comparison. The cold pipeline's six-row tail entries measure a different program. The following values are EVO worker time and delivered tokens during active windows. Three-stream token counts are aggregate.

| Context | Streams | Active windows | Mean worker window | Committed tokens/window |
|---|---:|---:|---:|---:|
| Short | 1 | 33 | 111.11 ms | 5.76 |
| Near 262K | 1 | 63 | 113.13 ms | 4.52 |
| Short | 3 | 32 | 228.12 ms | 16.31 |
| Near 262K | 3 | 40 | 225.82 ms | 13.45 |

The two suites have different prompts and tasks. They cannot isolate the causal effect of context length. The next paired test should hold task content fixed. Host phase boundaries include synchronization and communication, so use GPU events to split kernels before assigning a time share to attention or experts.

**Prompt lookup.** We tried the most recent prior occurrence of the longest matching suffix of up to 16 tokens, with minimum matches of 2, 3, 4 or 6 tokens. Each match proposed up to ten tokens. We used only the prompt or the prompt plus previously emitted tokens. Across the three unique 96-token coding answers, none of 63 active solo boundaries gained tokens over DSpark. With a minimum of two, prompt-only copying found seven matches, four with a correct first token. Substituting copies at every hit lost 23 tokens at these fixed boundaries. This does not rule out copying for repetitive code edits or retrieval.

**Longer drafts.** In 29 of 63 solo windows and 54 of 120 concurrent lane observations, all six tokens were committed with room for more. On those fixed boundaries, a perfect five-token extension could add at most 140 solo or 262 aggregate tokens before accounting for extra verification cost. These are opportunity counts, not predicted speedups. A longer chain needs actual second-pass logits and the correct hidden-state history. The older grouped expert replay reported milliseconds normalized to six rows. It does not establish that a wider window is free.
