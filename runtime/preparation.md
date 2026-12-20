# Offline preparation for Warmind 1214

The checkpoint comes from [Joshua Cartu (jcartu)](https://huggingface.co/jcartu/WARMIND-1214), built on [DeepSeek V4.1 Flash 1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214). See [model, engine and research credits](../CREDITS.md).

The target and draft have different representations. The target keeps the published native FP8 projections, E8M0 scales and MXFP4 expert blocks. The DSpark helper uses MXFP4 experts and Q8_0 for attention, shared and head tensors. Draft candidates are always checked by the target. Never use the helper as the target model.

These commands prepare components of [trial 1459](hybrid-1459.md) on Linux. Read the [remaining runtime requirements](hip/README.md#remaining-dependencies) before downloading anything. No script here installs a service, contacts another host or downloads weights. The input is a complete local copy of the pinned checkpoint. Use Python 3.11 or newer, NumPy for the draft and a C compiler for native expert conversion.

## 1. Validate the snapshot

~~~bash
export SNAPSHOT=/path/to/WARMIND-1214
export OUT=/path/to/new-preparation
python3 -m unittest discover
python3 runtime/check_weights.py --verify "$SNAPSHOT"
mkdir -p "$OUT"
~~~

Keep source and generated weights on a filesystem with enough space and support for hard links. These tools decline to overwrite existing output files. If a conversion stops partway through, inspect the existing files and use a new output directory.

## 2. Extract native dense tensors and build the draft

~~~bash
python3 runtime/prepare_dense.py "$SNAPSHOT" "$OUT/dense"
python3 runtime/prepare_dspark.py "$SNAPSHOT" "$OUT/WARMIND-1214-DSpark.gguf"
~~~

The dense converter uses eight weight and scale pairs per layer. It copies the original tensor bytes into 40 safetensors files, builds wm-fp8/model.safetensors.index.json and writes head.bf16 separately. The draft converter checks the input hashes of shards 44, 45 and 46. It constructs a GGUF v3 header using [layout metadata](dspark-layout.json) and converts 2,401 source tensors into 81 entries. No previous model file is needed. Reserve about 16 GB for these two steps in addition to the source.

The tested DSpark file has 7,966,294,016 bytes and SHA-256 **350edd1b82d59ffec4589cb96ec784e332605bfe138d1c067667fa5d905b7d5d**. Publication of the output file requires an exact match.

## 3. Prepare one expert layer

The prefill workers divide experts by ID. TP3 instead divides the rows *within* each expert. These layouts are not interchangeable. Layer 20 exercises both forms.

~~~bash
python3 runtime/prepare_experts.py "$SNAPSHOT" "$OUT/native" --layer 20
for role in front hub peer; do
  python3 runtime/partition_experts.py "$role" "$OUT/native" "$OUT/$role" --layer 20
done
for rank in 0 1 2; do
  python3 runtime/prepare_experts.py "$SNAPSHOT" "$OUT/expert377_20" --layer 20 --rank "$rank"
done
checks="$PWD/runtime/layer20.sha256"
(cd "$OUT" && sha256sum -c "$checks")
~~~

The partition commands print input offsets and output locations. Add **--write** to each partition command to materialize the slices. The front has no expert files for layer 20. Expect 7.22 GB of full native rows and 7.22 GB of TP3 files for this example, plus any selected prefill outputs. See [row dimensions](hybrid-1454.md#offline-expert-preparation).

For other layers, use the matching layer number and separate TP3 output directory. Consult [layout.json](layout.json) for the role-specific prefill files. The front includes additional reference files outside its active 0–10 layer range. The folded partitions reverse the normal worker order, assigning experts 160–383 to the hub and 0–159 to the peer. The peer's extra files hold experts 160–191. Do not load all these copies into GPU memory at once.

The TP3 owner reads some layers directly from the original shards. For those layers, the source loader needs the [offset index](index_experts.py) and the original checkpoint files under its working root. The layer 24 offset index was checked byte for byte against the original.

## 4. Build the sparse runtime view

The lab reused the tokenizer and tensor metadata from a specific 1017 GGUF. Only the first 5,832,704 bytes are used. No 1017 weight tensor is copied. The converter checks the prefix before and after updating source metadata. Follow the source repository terms for the [header file](https://huggingface.co/hyukudan/deepseek-v4.1-flash-gguf-mirror/tree/311b7b64963b8eaa38ef18800c62e8046fd44faf).

~~~bash
(
  set -eu
  cd "$OUT"
  url=https://huggingface.co/hyukudan/deepseek-v4.1-flash-gguf-mirror/resolve/311b7b64963b8eaa38ef18800c62e8046fd44faf/DeepSeek-V4.1-Flash-1017-Q2.gguf
  test ! -e metadata.prefix
  curl -fL --range 0-5832703 --max-filesize 5832704 "$url" -o metadata.prefix
  echo "7b19ad03051c86e536ba04bc02df28cfb44483437ca31841e37d2a70e8e812e1  metadata.prefix" | sha256sum -c -
)
~~~

Use a little-endian Linux host with a compiler supporting _Float16. Set CC=clang in the environment if cc is unavailable. The following checks rebuild each component and compare its SHA-256 digest without writing a second model. The last two commands read about 203 GB together. The output command below repeats the checks during conversion, so these separate verification runs are optional.

~~~bash
python3 runtime/prepare_view.py "$SNAPSHOT" "$OUT/metadata.prefix" "$OUT/dense/head.bf16" --verify-aux
for layer in 1 14; do
  python3 runtime/prepare_engram.py "$SNAPSHOT" "$layer" --verify
done
~~~

Use a sparse-capable filesystem with over 210 GB free in addition to the inputs. The resulting file has a logical size of 365,713,686,528 bytes. Ordinary file copies may allocate every hole. Keep the output separate from live weights.

~~~bash
python3 runtime/prepare_view.py "$SNAPSHOT" "$OUT/metadata.prefix" "$OUT/dense/head.bf16" --output "$OUT/WARMIND-1214.gguf"
du -h "$OUT/WARMIND-1214.gguf"
~~~

**This GGUF is a sparse view for the custom engine.** Passing it to a generic GGUF loader could silently read zeros. The engine supplies native projections, expert weights and the BF16 head separately. The view also carries a Q8_0 compatibility head. The 603 auxiliary tensors follow the original FP16/FP32 layout. Engram rows store 256 FP8 bytes followed by eight scale bytes. The header, dimensions, offsets and expected hashes are specified in [view-layout.json](view-layout.json) and the two converters. The view builder streams both tables directly. Do not generate standalone Engram outputs unless separately needed.

## 5. Integration boundary

Continue with [ranked vocabulary and helper inputs](helper.md) and the [direct TP3 owner](direct-owner.md). The prefill and decode executables, controller and runtime sandbox still require integration. The prepared files alone cannot start inference. See the [HIP build notes](hip/README.md) and [agent handoff](../SETUP.md#agent-prompt).


## Validation against the cluster

* All 40 dense files, the index mapping and the BF16 head matched the deployment. The draft rebuilt from the original shards measured 7,966,294,016 bytes and matched SHA-256 `350edd1b82d59ffec4589cb96ec784e332605bfe138d1c067667fa5d905b7d5d`.
* We checked 1,491 sampled expert rows across 45 front, 105 hub and 177 peer files. For each row, we compared the first, middle and last 17-byte blocks to independently repacked source data. This checks partition offsets and packing at those locations. Whole-file equality for all expert slices remains untested.
* Both full Engram streams matched the original build checksums. Three 4,096-row samples per table matched the deployed view. The public HTTP range returned the expected header. The patched header, 603 auxiliary tensors and compatibility head matched their reference digests. All 451 expected data regions matched the deployed file at 4 KiB granularity. We verified the components independently without materializing a second complete sparse output.
