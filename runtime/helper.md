# Build the remote draft helper

Thanks to [hyukudan and the Strix Halo Engine Lab contributors](https://github.com/hyukudan/strix-halo-engine-lab) for DSpark support and the vocabulary pack. See [credits and dependencies](../CREDITS.md).

The build 1132 prefill pipeline runs a helper on the front node. It supplies speculative drafts and final-layer expert work to the hub. The TP3 decoder has its own draft path. Start with the [offline preparation guide](preparation.md) and the [HIP requirements](hip/README.md).

## Vocabulary and helper inputs

The [vocabulary pack](https://huggingface.co/hyukudan/DeepSeek-V4.1-Flash-1017-strix-dense-U6/tree/289359b3992d3f7838c5c7cbde9390efa09fd870/aux/vocab) supplies ranked token IDs. This auxiliary download does not replace the 1214 model. The first command lists URLs. The second fetches only the 28 binary vocabulary files, checks the pinned digests and refuses conflicting files. The same pack is used on all ranks.

~~~bash
python3 runtime/fetch_vocab.py
python3 runtime/fetch_vocab.py --download "$OUT/weights"
checks="$PWD/runtime/vocab.sha256"
(cd "$OUT/weights" && sha256sum -c "$checks")
~~~

On the front, prepare full layer 39 once, then split it into two groups of 192 experts. Skip the first command if those full native matrices are already present.

~~~bash
python3 runtime/prepare_experts.py "$SNAPSHOT" "$OUT/native" --layer 39
python3 runtime/helper_inputs.py "$OUT/native" "$OUT/helper-bank"
~~~

## Compile against matching engine archives

~~~bash
export ENGINE_ROOT=/path/to/strix-halo-engine-lab
export ENGINE_BUILD=/path/to/engine-build
export TRELLIS_LIB=/path/to/libstrix_trellis.a
export ROCM_PATH=/opt/rocm
bash runtime/hip/helper/build.sh "$OUT/helper-build"
~~~

This produces the helper executable only. The build uses the modified DSpark device implementation, layer 39 kernels and the engine's prebuilt static archives. Set GCC_TOOLCHAIN if using a private GCC installation. The helper requires weights/WARMIND-1214.gguf, weights/WARMIND-1214-DSpark.gguf, weights/vocab, part0 and part1 under its working directory. Use the two directories from helper-bank. Supply a private local session155 file containing 32 random bytes shared only with the hub client. Never commit it. The helper expects no arguments during service.

Set WM_IFACE_0, WM_LEAF_0 and WM_HUB_0 as described in [the network settings](hip/README.md#network-settings-for-the-exported-tp3-workers). The helper listens on the front's private address on TCP 50997 for one hub connection. The protocol sends the session value in cleartext. Use a physically private direct link. Do not expose it to a shared network. Startup order, the matching client and service supervision remain separate integration work.

The helper linked on a BOSGAME M5 using the lab archives and ROCm 7.2.4. The full inference test ran with the installed helper. The freshly linked portable helper has not yet served a request. The downloader reproduced all 28 vocabulary hashes on a separate host.
