# Runtime reference for trials 933, 994 and 1132

For the latest combined workflow, see [trial 1459](hybrid-1459.md) and the [GPU source inventory](hip/README.md). The planner covers prefill only for that workflow.

This tool prints the command for one role. It does not install software or change the machine. The original executable SHA-256 digests for all three builds are in [plan.py](plan.py). They were checked against the benchmark artifacts. A rebuild may have a different digest.

Run the examples below from the runtime directory. The planner defaults to 933. Use `--build 1132` for the [recommended hybrid reference](results-1132.md) or `--build 994` for the previous version. These are documentation addresses. Replace them with the hub addresses on the two separate USB4 networks.

```sh
python3 plan.py hub 192.0.2.1 --build 1132
python3 plan.py peer 198.51.100.1 --build 1132
python3 plan.py front 192.0.2.1 --build 1132
```

Add `--check-engine` to verify a local `./cut933`, `./cut994` or `./cut1132` against the exact role. The command uses loopback HTTP. Keep the worker transport isolated on trusted direct links. Do not expose the inference or rank ports to the Internet.

## What the sandbox must supply

- Ubuntu 24.04 LTS, kernel 7.0.0-44-generic in the measured run, gfx1151 with the ROCm 7 HIP runtime, and the respective custom executable. The hub and peer binaries differ.
- The compatible model view in `weights/WARMIND-1214.gguf` (logical length 365,713,686,528 bytes), prepared FP8 tensors under `wm-fp8`, the role-specific expert shards and auxiliary files. Logical file length alone cannot verify populated data. Never manufacture a blank or truncated file to match it.
- The draft helper on the front, a compatible vocabulary, and `weights/WARMIND-1214-DSpark.gguf` (7,966,294,016 bytes) on the front and hub. The hub uses rank-zero draft placement. The CLI policy reads `fixed:4` and the custom hub's draft-depth file held 5. These settings belong to this specific engine.
- A fresh shared stage authentication file named `stage.token` provisioned privately, the compatible cache identity in `WM_CACHE_TAG`, and independent writable cache directories. Never copy a different model's cached state. The measured environment had `wm-mode` set to 18 and both prompt row files set to 2048.
- The original base feature markers and the additional benchmark markers printed by the tool. Start the draft helper, hub, peer, then front. The harness applied the additional markers once the workers were live. The front also had `slab-bench` during Python and coding speed measurements, removed for the cold long retrieval. Python validation used `sample230` and `wm-audit-on` on both downstream ranks. The split and binary hashes stayed fixed across those tests.

The engine, helper, weight conversion and base sandbox are still required separately. The commands describe the measured deployment with portable paths. They have not been validated on a clean installation. The benchmark client in the parent directory can exercise an existing compatible endpoint independently.

## Compare a prepared layout

Run on each machine using its own role and sandbox directory.

```sh
python3 runtime/check_layout.py front /path/to/front
python3 runtime/check_layout.py hub /path/to/hub
python3 runtime/check_layout.py peer /path/to/peer
```

[Layout inventory](layout.json) records relative names and logical byte lengths from the three shared benchmark sandboxes. The checker matched 117 front, 177 hub and 248 peer entries on the original machines. It follows symlinks and inspects metadata only. A matching size cannot detect changed bytes or unpopulated sparse extents. Verify the original checkpoint independently. A mismatch flags a difference from this environment. Some files support other experiments and may be unused in a particular forward pass.

The inventory excludes private session data, keys, model contents, caches, temporary files, executable binaries and machine-specific paths. It cannot generate shards. Use the [offline converters](preparation.md) for the supported preparation steps.

## Check both USB4 paths on Linux

Run [check_usb4.py](check_usb4.py) at each end during a sustained request. Substitute the local interface name and the remote USB4 IPv4 address. Repeat on the second hub interface with its own peer.

```sh
ip -br -4 address
python3 runtime/check_usb4.py thunderbolt0 --peer "$PEER" --seconds 10
ss -tn
```

The script reads Linux sysfs and performs a route lookup. It sends no test traffic. Check carrier, lane count and speed in each direction. The reference cluster negotiated two 10 Gb/s lanes each way at all four endpoints. The 20 Gb/s raw rate includes protocol overhead. Observed rates include all interface traffic during the sample and can be zero between bursts.

Both hub links here share a link-local subnet. An ordinary route lookup picks the first interface for both peers. The engine binds the second connection to the second device. If `unbound_matches` is false, check the socket scope in `ss -tn` and compare counters at both ends before diagnosing a routing issue. For a new setup, distinct subnets per cable simplify route selection.
