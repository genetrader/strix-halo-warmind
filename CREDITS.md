# Credits and provenance

## Model and weights

**[Joshua Cartu (jcartu)](https://github.com/jcartu)** published [WARMIND-1214](https://huggingface.co/jcartu/WARMIND-1214/tree/d0b47064f3c10fd4d4a8f02badc9427bf9e3c9d0). We used his edited checkpoint. His [model card](https://huggingface.co/jcartu/WARMIND-1214/blob/d0b47064f3c10fd4d4a8f02badc9427bf9e3c9d0/README.md) documents the norm-preserving edit to 132 tensors in 33 layers. The [WARMIND project](https://github.com/jcartu/WARMIND) describes his related work.

**[DeepSeek](https://huggingface.co/deepseek-ai)** created the [DeepSeek V4.1 Flash 1214 base model](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/8108c1f477ea07125394e8be834696f6f9b13cfe). The WARMIND card identifies that base revision and carries forward DeepSeek's [MIT license](https://huggingface.co/jcartu/WARMIND-1214/blob/d0b47064f3c10fd4d4a8f02badc9427bf9e3c9d0/LICENSE). Download the weights from the publisher. This repository distributes no model weights.

## Code and data used by this recipe

- **[hyukudan and Strix Halo Engine Lab contributors](https://github.com/hyukudan/strix-halo-engine-lab)** provided the engine foundation, AMD HIP kernels, DeepSeek attention and expert operations, and DSpark support. The lab modified [this engine revision](https://github.com/hyukudan/strix-halo-engine-lab/tree/8c9bcb957c432f529fe47b09d7f8cc010d8a9bbc). Our [HIP export](runtime/hip/README.md) includes adaptations for this cluster. Retain the [Apache 2.0 license](runtime/hip/LICENSE) and source notices.
- **[Strix Trellis](https://github.com/hyukudan/strix-trellis)** supplies required helper libraries. See the [helper build](runtime/helper.md) and [included Apache 2.0 terms](runtime/hip/strix-trellis-Apache-2.0.txt).
- **hyukudan** also published the [ranked vocabulary](https://huggingface.co/hyukudan/DeepSeek-V4.1-Flash-1017-strix-dense-U6/tree/289359b3992d3f7838c5c7cbde9390efa09fd870/aux/vocab) and [GGUF mirror](https://huggingface.co/hyukudan/deepseek-v4.1-flash-gguf-mirror/tree/311b7b64963b8eaa38ef18800c62e8046fd44faf) used in preparation. The 1017 GGUF contributes tokenizer and layout metadata only. The target weights come from WARMIND-1214.
- **[AMD ROCm and HIP](https://github.com/ROCm/rocm)** provide the compiler and GPU runtime. The lab tested gfx1151 with ROCm 7.2.4.

## Experiments and comparisons that informed the work

These projects helped us choose tests and interpret results. Their published speeds are separate from our measurements. Listing them here does not imply endorsement or that their code runs in the benchmark.

| People and projects | What we studied |
|---|---|
| [Donato Capitella (kyuz0)](https://github.com/kyuz0/strix-halo-ds4-toolbox) and [ds4 experiments](https://github.com/kyuz0/ds4/pull/2) | Layer splitting, memory budgeting and two-node TCP comparisons. |
| [Shoestring-dev and StrixFold contributors](https://github.com/Shoestring-dev/StrixFold), [KevLusive's StrixFold-1214](https://github.com/KevLusive/StrixFold-1214) | BOSGAME M5 USB4 behavior, prompt design and two-node prefill comparisons. |
| [neuhaus and Donnerkeule contributors](https://github.com/neuhaus/donnerkeule/tree/main/tools/usb4-h2h), [StrixFold hardware notes](https://github.com/neuhaus/strixfold/blob/main/docs/BOSGAME-M5.md), [hyukudan's USB4 driver](https://github.com/hyukudan/strix-halo-usb4-driver) | Link negotiation, host-to-host settings and topology. The reported hybrid uses TCP over USB4. |
| [Christopher Owen's spark-ds41f](https://github.com/christopherowen/spark-ds41f) and [MiaAI Lab's four-Spark recipe](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks) | Spark serving comparisons and index-query batch sizing. The latter motivated an AMD test of 32, 64 and 128 queries. |
| [Bonelli Systems' Pico recipe](https://github.com/bonellisystems/DeepSeek-V4.1-1214-Flash-Pico-4x-DGX-Spark) | Speculative decoding, prompt-copy proposals and concurrency comparisons. |
| [Charlie12345's ROCmFPX-Engine](https://github.com/charlie12345/ROCmFPX-Engine), [vLLM-AMD](https://github.com/charlie12345/vLLM-AMD) and [engine fork](https://github.com/Charlie12345/strix-halo-engine-lab) | AMD scheduling, draft confidence, batched cache commits and hyper-connection kernels. |
| [XxChonkExX's Vulkan-VM](https://github.com/XxChonkExX/Vulkan-VM) and [llama.cpp contributors](https://github.com/ggml-org/llama.cpp) | Shared memory and earlier distributed inference alternatives. |

The benchmark values here were measured on two BOSGAME M5s and one GMKtec EVO X2. This repository documents the hybrid layer placement, cache conversion and transfer, TP3 adaptations, scheduling experiments and verification results. Please preserve the upstream credits when sharing derivatives.
