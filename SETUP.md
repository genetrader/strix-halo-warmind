# Set up a three-node Warmind test

[Current 1132 serving configuration and experimental 1701/1704 recipe](runtime/trial-1701.md)

The checkpoint comes from [Joshua Cartu (jcartu)](https://huggingface.co/jcartu/WARMIND-1214), built on [DeepSeek V4.1 Flash 1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214). See [model, engine and research credits](CREDITS.md).

**Start here before downloading weights.** You can check the network, generate role-specific commands, verify prepared artifacts and benchmark a compatible server today. A clean machine cannot yet reproduce the full hybrid benchmark, including trial 1488, from this repository alone. The remaining work includes linking the prefill and decode runtimes, preparing their working directories and orchestrating the three nodes. [Copy the agent prompt](#agent-prompt) if you want help checking your setup.

## 1. Get the tools

On each Linux host with Git and Python 3.10 or newer, run the following. These tools use the Python standard library. The last command only prints a download plan.

```
git clone https://github.com/genetrader/strix-halo-warmind.git
cd strix-halo-warmind
python3 -B -m unittest discover
python3 runtime/check_weights.py
```

Passing tests confirms the tools work locally. It does not start inference.

## 2. Identify the three roles

| Role | Reference hardware | Connection | Work |
|---|---|---|---|
| Front | BOSGAME M5, 128 GB | USB4 to hub | Layers 0–10, local HTTP, draft helper |
| Hub | GMKtec EVO X2, 128 GB | One USB4 link to each M5 | Rank 0 of layers 11–39, forwarding |
| Peer | BOSGAME M5, 128 GB | USB4 to hub | Rank 1 of layers 11–39 |

Use separate management networking. The reference systems ran Ubuntu 24.04 LTS with a gfx1151 GPU and ROCm 7. The measured front linked to HIP 7 from ROCm 7.2.4. Use [AMD's Linux install guide](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/) to check support for your actual OS and hardware. No custom Linux kernel build is implied by the HIP kernels below.

```
uname -r
free -h
df -h .
rocminfo | grep -m1 gfx1151
ls -l /dev/kfd /dev/dri/render*
ip -br -4 address
```

On both ends of each link, follow the [USB4 check](runtime/README.md#check-both-usb4-paths-on-linux). Replace the interface and peer address with local values. Record RX and TX lanes, negotiated speed and the selected route. Distinct subnets simplify routing. Keep the rank ports on trusted links.

## 3. Check what you have before the large download

| Component | Where to get it | Status |
|---|---|---|
| Role planner, checks and benchmark client | This repository | Included |
| Trial 1459 source and offline tools | [HIP components](runtime/hip/README.md), [MXFP4 and KV tools](runtime/hybrid-1454.md) | Partial source package with Linux tests |
| Native FP8, BF16, MXFP4, prefill partitions and DSpark conversion | [Offline preparation](runtime/preparation.md) | Scripts included. Requires the pinned source checkpoint. |
| Base engine | [Strix Halo engine lab](https://github.com/hyukudan/strix-halo-engine-lab) | Upstream starting point. Its normal build does not supply the trial 1132 changes. |
| Warmind 1214 source checkpoint | [Pinned Hugging Face revision](https://huggingface.co/jcartu/WARMIND-1214/tree/d0b47064f3c10fd4d4a8f02badc9427bf9e3c9d0) | Separate download, subject to its [model license](https://huggingface.co/jcartu/WARMIND-1214/blob/d0b47064f3c10fd4d4a8f02badc9427bf9e3c9d0/LICENSE) |
| Three role-specific engines | [Check releases](https://github.com/genetrader/strix-halo-warmind/releases) | No portable trial 1132 package published |
| Sparse target view and Engram tables | [Preparation guide](runtime/preparation.md#4-build-the-sparse-runtime-view) | Source and verification commands included |
| Ranked vocabulary and DSpark helper | [Pinned vocabulary download and helper source](runtime/helper.md) | Requires compatible engine archives |
| Direct TP3 loader | [Owner input tools and build instructions](runtime/direct-owner.md) | Source included |
| Base runtime directories, feature markers and startup scripts | Matching prepared deployment | Not included. The [layout inventory](runtime/layout.json) describes reference files only. |

**If you only have this Git repository, stop before downloading the model for this recipe.** A standard GGUF or upstream executable cannot replace the artifacts above. A compatible prebuilt package could avoid local compilation. It would need tested gfx1151 binaries, a matching runtime, configurable network addresses, dependency notices, preparation tools and a clean three-node installation test.

### What runs in custom GPU code

The measured build uses custom HIP kernels for FP8 projections, routed expert gate/up and down operations, and attention index scoring. It preserves the native FP8 and MXFP4 weight formats. The front batches 4,096 prompt rows and reuses layer-zero query results for repeated tokens. Workers batch 2,048 expert rows and run packed projections in two 1,024-row tiles. The front reuses two 160 MiB transfer buffers. These last scheduling and transport changes also require engine code. [Measurements and limitations](runtime/results-1132.md) cover the full hybrid run. The [combined 1459 suite](runtime/hybrid-1459.md) passes the processed prompt to a separate TP3 decoder and overlaps cache conversion with weight loading.

## 4. Optional source download for a prepared toolchain

Use one staging machine. The pinned snapshot is about 510 GB decimal, before caches, conversion and prepared shards. Budget additional working space. Review the model terms and [Hugging Face CLI instructions](https://huggingface.co/docs/huggingface_hub/en/guides/cli) first. The full download below is optional and can be expensive.

```
hf download jcartu/WARMIND-1214 --revision d0b47064f3c10fd4d4a8f02badc9427bf9e3c9d0 --local-dir ./warmind-source
python3 runtime/check_weights.py --verify ./warmind-source
```

The verifier checks the pinned checksum list and reads all 48 shards plus seven metadata and license files. It does not convert or execute model code. The source snapshot contains safetensors. The two GGUF paths in the launch commands are outputs of a separate preparation process.

## 5. Inspect a prepared deployment

Run one planner command per machine. Substitute the hub's actual address facing the front for the first two commands and the hub's address facing the peer for the third. The example addresses are reserved for documentation.

```
python3 runtime/plan.py front 192.0.2.1 --build 1132
python3 runtime/plan.py hub 192.0.2.1 --build 1132
python3 runtime/plan.py peer 198.51.100.1 --build 1132
```

These print arguments only. For a matching sandbox, run the planner from that directory using an absolute path to the script and add `--check-engine` to compare `./cut1132` against its role's measured SHA-256. A portable rebuild would have a different hash. Inspect the [layout and runtime requirements](runtime/README.md) separately. The original executables contain site-specific network or file references. Changing a printed argument does not guarantee portability.

With a complete compatible deployment, provision a new private stage token across the three roles and use independent cache directories. Start the draft helper, hub, peer and front in that order. Verify the model with a short generation before testing long context. For the original loopback configuration, run the [benchmark sequence](README.md#run-the-measurements) on the front with these values.

```
export CHAT_URL=http://127.0.0.1:18124/v1/chat/completions
export MODEL_ID=Warmind-1214-Native-Strix-3
```

## Agent prompt

```text
Help me evaluate https://github.com/genetrader/strix-halo-warmind for the combined trial 1459 on three AMD Strix Halo machines. Read SETUP.md, runtime/hybrid-1459.md, runtime/hybrid-1454.md and runtime/hip/README.md first. Distinguish build 1132 prefill from the TP3 decoder and identify any missing source and artifacts. Work only on the machines I identify. Start with read-only checks of Ubuntu, GPU architecture, HIP runtime, storage, memory, and both USB4 paths. Keep active services running. Report the front, hub and peer roles and both negotiated link directions.

Run the repository tests and print the trial 1132 plans using my hub addresses. Inventory the engine binaries, custom HIP build, preparation tools, draft helper, vocabulary, model files and markers. Check hashes and sizes where available. If anything is missing, list exactly what is missing and stop before large downloads or service changes. Never invent a release URL, create dummy weights, expose secrets or claim an upstream build reproduces this recipe.

If I have a complete compatible runtime and authorize deployment, preserve rollback, prepare the matching sandbox, start helper, hub, peer and front, then verify a real short generation. Benchmark cold retrieval and Python separately. Report prompt counts, cached tokens, solo and three-stream aggregate decode including drain, and output consistency. Distinguish my measurements from the published ones.
```
