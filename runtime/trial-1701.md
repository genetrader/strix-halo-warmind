# WARMIND-1214 | Hybrid recipe and checkpoint admission

[Setup](../SETUP.md) · [Weight preparation](preparation.md) · [HIP sources](hip/README.md) · [Cache bridge](kv_bridge.py) · [Trial counts and elapsed seconds](results-1701.json) · [Credits](../CREDITS.md)

## Pick a path

**General chat.** Our deployment 1705 uses the [1132 engine](results-1132.md) on all three machines. Two 128 GB BOSGAME M5s connect to the 128 GB GMKtec EVO X2 over USB4. The front M5 handles layers 0–10. The EVO and other M5 split the downstream stage. The same pipeline can generate replies to new prompts. The 1132 benchmark measured 1,069.12 tok/s on 262,066 uncached retrieval tokens and 932.80 on a 75,785-token Python prompt. Separate 256-token coding tests averaged 39.55 solo and 50.57 aggregate for three. Those are prior reference measurements. Deployment 1705 reuses these binaries and was checked for real completions, without rerunning the throughput suite.

**Research hybrid.** Trial 1701 combines a modified prefill front end with a separate TP3 decoder. Trial 1704 exercises verified saved histories with staggered admission. Both use Joshua Cartu's WARMIND-1214 checkpoint with native MXFP4 experts and FP8 projections. We did not requantize the weights. The scripts in this repository support preparation, planning, verification and measurement. The full lab builds, service supervisor and the general arbitrary-prompt handoff into TP3 are not bundled. Installing the Python utilities alone will not produce these speeds.

## Reconstruct the 1132 configuration on a prepared installation

1. Follow SETUP.md for the engine, dependencies, tokenizer, weight verification and topology. Keep independent working directories per role. Identify the hub by its two working USB4 network links. Do not infer connectivity from the cable label.
2. From the repository root run the planner for each role with the corresponding USB4 address. Replace documentation addresses with your own. The planner prints the expected options and binary checksums. Inspect the plan before executing any launch.

~~~sh
python3 runtime/plan.py front 192.0.2.1 --build 1132
python3 runtime/plan.py hub 192.0.2.1 --build 1132
python3 runtime/plan.py peer 192.0.2.1 --build 1132
~~~

3. Reuse the model preparation and original 11-layer cut. Give each role a private cache. Our 1705 deployment kept the original working directories intact. Enable window602, window609 and six613 on all nodes. Use packed315 and pad892 on the front, ready885 on hub and peer, pulse655 on front and peer. These are marker files interpreted by the matching lab build. Preserve the planner environment, 524288-byte stage peer chunk and hub peer thread. Do not enable diagnostic benchmark mode on a user-facing endpoint.
4. Start the matching draft helper, then hub and peer, then front after the hub has sufficient loading headroom. Preserve memory monitoring. Confirm the binary and working directory on every machine. Verify a real reply, then streamed generation, multiple independent clients and cache reuse. Check the model ID against the endpoint's model list. The tested model is Warmind-1214-Native-Strix-3 with a 262,144-token total context budget.

## Reconstruct the experimental stages

1. **Prefill.** Use 4,096-row front blocks and two 2,048-row downstream chunks. Trial 1701 activated two FP8 projection changes on the front M5, query B and first output. Across five isolated layer replays the median savings were 1.66% and 1.01% for those operations. Cold processing took 244.436 seconds versus 244.720 in 1663. Run-to-run noise can account for that difference.
2. **Checkpoint choice.** Compute the actual common token prefix. In this particular fixture the earlier end was 261,745 and the later end was 262,017. Reusing 48 extra tokens on five requests saved 48 verification windows across an earlier matched suite. Never use these lengths as constants for unrelated conversations. Check token identity, model, layout, parent, sequence, per-rank state and draft hashes before use.
3. **Switch.** Convert the changed rows to TP3 ownership while loading native expert matrices and draft state. Both checkpoints were ready 16.078 seconds after cold completion. Decode dispatch was at 36.375 seconds. The first TP3 retrieval output arrived at 48.488 seconds. This delay is separate from the cold engine's own answer. The 1704 saved-state restart took 47.530 seconds to first retrieval output and skipped cold processing.
4. **Decode.** Use three-way tensor parallel target verification with DSpark proposals. Keep up to three active requests and admit additional requests at window boundaries. Preserve the exact accepted token stream. Persist the consumed prefix only. When a length stop occurs the last emitted token may still require replay. A predicted stop ID is not part of the consumed cache.
5. **Rolling admission.** Publish fully committed and verified bindings into an immutable lookup snapshot. Extend the running native plan only for the keys requested in the current admission. Require matching acknowledgements before relying on new bindings. See [portable selection logic](rolling.py) and [offline tests](../test_rolling.py). The caller supplies the journal, rank checks and worker protocol. This extracted example has no GPU or network dependencies.
6. **Trial 1704.** One request entered window 589. Two additional saved prefixes were bound in 590. Three requests shared windows 591 and 592. Each processed 15 additional prompt tokens. The group finished in 2.547 seconds from the first submission. The checkpoints were already committed. Publication under perpetual load still needs validation. Our research HTTP adapter assumes a verified prefix, at most 2,048 new input IDs and a 150-entry catalog.

## Compare like with like

| Measurement | 1701 fresh | 1704 cached |
|---|---:|---:|
| Short active solo / three total, tok/s | 47.60 / 75.74 | 53.10 / 72.12 |
| Near 262K active solo / three total, tok/s | 42.41 / 63.01 | 41.14 / 63.61 |
| Near 262K loaded request solo / three total, tok/s | 26.71 / 42.46 | 26.99 / 42.57 |

Active decode covers the common interval after all streams start until the first finishes. Loaded request throughput includes suffix replay and request drain but excludes process launch and cold prefill. In 1701 the 96-token long coding outputs finished in 3.595 seconds solo and 6.783 seconds for three on average. Both suites matched 1,740 reference output IDs and 6,666 checked positions each. These deterministic fixtures do not measure general coding quality. The active rates are distinct from the older 1132 coding protocol.

Rebuild the chart with Python, Playwright and an installed Chrome using the following command.

~~~sh
python assets/render_benchmark.py
~~~
