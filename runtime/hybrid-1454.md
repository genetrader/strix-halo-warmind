# Trial 1454 hybrid recipe

[Benchmark data](results-1454.json) · [Custom GPU sources](hip/README.md) · [Install inventory](../SETUP.md)

The test used native mixed-precision Warmind 1214 weights, DSpark speculation, three 128 GB Strix Halo systems and two dedicated M5-to-EVO USB4 links. The model stayed at its published mixed precision. FP8 projections and native MXFP4 experts have distinct formats. No further model quantization was applied.

## Execution order

1. Prepare the [1132 front, hub and peer plans](README.md). Use the [1132 settings](results-1132.md) for prefill. The front processes layers 0–10. The hub and peer split downstream work. The measured run used 4,096-row front blocks, downstream chunks of 2,048 rows, dual checkpoint capture and parallel forwarding.
2. Ingest 262,066 tokens cold. Check zero prefix hits and the retrieval answer. Trial 1454 recorded 245.7004 s of prefill and captured checkpoints at positions 261,633 and 262,017. The prefill engine also answered the cold question.
3. Stop the prefill workers and preserve the snapshots. The two full expert layouts exceed the per-node memory budget. Convert the front attention state for layers 0–1, retain the DSpark draft state, and combine the native cache partitions for layers 2–10 and 11–39. Check the token digest and reconstructed bytes on every rank before accepting a checkpoint.
4. Load TP3 expert owners on the same three machines. Each holds all 384 experts for its assigned rows across layers 2–39. Check the calibration output, park the owners, then import their GPU memory into the TP3 decoder. The [source notes](hip/README.md) describe the external launcher requirements.
5. Route each request to the longest exact prefix leaving at least one input token. The three retrieval requests needed 49, 433 and 435 more tokens. Queue up to eight known-input frames ahead. Skip draft work when every live request has more than six known prompt tokens remaining. Resume speculation as soon as any lane needs it.
6. Compare retrieval, near-limit coding, and short controls against the same reference token IDs. Test solo and two different three-request orders. The trial matched all 12 retrieval, 864 long-coding and 864 short-control output tokens. This is a regression check on these prompts.

## Timings

| Phase | Solo | Three total |
|---|---:|---:|
| Cold prefill | 1,066.61 | — |
| Short active decode | 50.74 | 67.72 |
| Short request including replay and drain | 46.96 | 60.87 |
| Near-262K active decode | 37.80 | 57.31 |
| Near-262K request including replay and drain | 16.58 | 26.84 |

All rates are tokens/s. Pool emitted tokens and time across repetitions. Active decode counts tokens after every stream has emitted its first window through the first stream finishing. Request timing includes all 96 generated tokens per coding response. Short solo uses two 17,408-token prefixes. The triple includes a third 1,024-token control. Long prompts share 261,633 cached tokens and add 182–184 tokens. These are distinct requests in a staged suite. The public HTTP client uses different workloads and timing.

The switch took 19.72 s through both conversions. TP3 expert loading and calibration took another 85.67 s, excluding front setup. The first matching retrieval token arrived 37.63 s after decoder dispatch. These intervals do not cover every startup cost. The whole suite took 563.66 s before restoration.

## Offline expert preparation

Use Linux, Python 3.11+ and a C compiler. Run from the repository root. Verify the [pinned snapshot](../SETUP.md) first. A developer with the weights can test one layer without starting any service.

~~~bash
python3 -m unittest discover
python3 runtime/prepare_experts.py "$SNAPSHOT" ./native --layer 20
for rank in 0 1 2; do
  python3 runtime/prepare_experts.py "$SNAPSHOT" ./expert377_20 --layer 20 --rank "$rank"
done
~~~

The first command after the tests produces three 2,406,481,920-byte files. The rank commands produce another 7,219,445,760 bytes in total. Choose a new output directory for each TP3 layer. Existing files are never overwritten. The converter uses the original [C transform and inverse check](experts1214.c). It reorders packed nibbles and preserves each E8M0 scale. The new [offline wrapper](prepare_experts.py) writes the row selection locally without the lab's SSH orchestration.

| Rank | Gate and up rows | Down rows | Bytes per layer |
|---|---|---|---:|
| 0, front M5 | 0–767 | 0–1,919 | 2,506,752,000 |
| 1, EVO | 768–1,535 | 1,920–3,199 | 2,205,941,760 |
| 2, peer M5 | 1,536–2,303 | 3,200–5,119 | 2,506,752,000 |

For layer 20 the original full gate SHA-256 was **a4f4eb1ed8880a10ac312b43783fec11a8698ae698300376a9921d24e851eee2**. The standalone wrapper reproduced all three original layer 20 native hashes on an M5. All three rank file hashes matched independent slices read from the original native files. After generating both sets from the repository root, check the six files with **sha256sum -c runtime/layer20.sha256** using the [published checksums](layer20.sha256). The layer 24 source offset map also matched the lab map byte for byte. A complete 40-layer conversion and clean deployment remain unverified.

## Incremental transfer experiment

[KV bridge](kv_bridge.py) includes the binary row layout, a reversible delta transform and exact prefix selection. Supply a trusted matching base, verify its hash and the final reconstructed hash, and use full transfer when the base is absent or changed. This code expects already-parsed native arrays. It does not open a socket or parse arbitrary engine snapshots.

Trials 1455–1456 reused the same 261,632-token base on all three nodes. For position 262,017 the links carried two left partitions plus one right partition. Payload dropped from 331,765,356 to 3,678,828 bytes. Transfer time fell from 2.266 to 1.125 s. Each rank reconstructed 236,823,144 identical bytes from its base and 2,924,136 changed bytes. These follow-up measurements are separate from the trial 1454 rates.

## Optimization targets

Target 1,500 cold prefill, 50 solo and 75 combined active tokens/s. Keep precision and output checks fixed. Prioritize overlapping cache conversion with expert loading, reducing the time needed to switch layouts, and profiling front and downstream kernels separately. Measure both first-token latency and aggregate throughput before promoting a change.
