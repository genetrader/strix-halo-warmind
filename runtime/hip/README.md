# GPU source for the 1132 → TP3 handoff

The GPU sources adapt [hyukudan’s Strix Halo Engine Lab](https://github.com/hyukudan/strix-halo-engine-lab) and use Strix Trellis. See [upstream revisions, contributors and licenses](../../CREDITS.md).

These development sources pair the original hybrid components with the [trial 1487 decoder](../trial-1487.md). They require a matching [Strix Halo Engine Lab](https://github.com/hyukudan/strix-halo-engine-lab) tree. The lab used Linux, AMD gfx1151, ROCm 7.2.4, C++20, the OpenSSL development headers and a locally modified engine tree. The public checkout of the upstream project has not been validated as a drop-in replacement.

| Source | Role |
|---|---|
| [frontkern1132.hip](frontkern1132.hip), [kernel1132.hip](kernel1132.hip), [group1126.inc](group1126.inc) | Batched prefill. The specialized grouped path checks 16-row batches with limits of 1,920 front and 1,536 downstream batches. |
| [shared1383-773.hip](shared1383-773.hip), [hc773.inc](hc773.inc) | TP3 expert loading, calibration, retention and GPU memory export. |
| [shared1487-1149.hip](shared1487-1149.hip), [hc1149.inc](hc1149.inc) | TP3 decoding with DSpark, three request lanes and known-input handling. |
| [source430.hpp](source430.hpp), [tp3_plan365.hpp](tp3_plan365.hpp) | Native expert slices and tensor split geometry. |
| [link_config.hpp](link_config.hpp) | Runtime interface and peer discovery settings adapted for this public export. |

## Check the translation units

~~~bash
export ENGINE_ROOT=/path/to/matching/strix-halo-engine-lab
export ROCM_PATH=/opt/rocm
bash runtime/hip/compile.sh --check
bash runtime/hip/compile.sh --objects ./warmind-objects
~~~

Set GCC_TOOLCHAIN for a private GCC installation or HIP_CLANG for a different compiler path. Use --check for a syntax-only pass. The objects command requires a new directory. All four exported units passed syntax checks and compiled to ELF objects on a BOSGAME M5 with the matching lab headers and ROCm 7.2.4. Warnings included deprecated OpenSSL SHA interfaces. Object generation alone does not produce executables. The two prefill objects are separate role variants. The decoder link used the linker option -Wl,--wrap=hipMemcpy.

## Network settings for the exported TP3 workers

Set WM_IFACE_0 on each machine to its first direct interface. Set WM_IFACE_1 on the EVO to its second direct interface. Link 0 joins rank 0 to rank 1. Link 1 joins rank 2 to rank 1. WM_HUB_0 and WM_HUB_1 are the EVO addresses, WM_LEAF_0 and WM_LEAF_1 are the corresponding M5 addresses. Set those four IPv4 variables consistently across all three hosts. The lab addresses were removed. These sockets use TCP 53024–53025 and 54228–54229 on trusted private links. The workers depend on controller coordination. Do not expose the ports publicly.

## Remaining dependencies

The planner prints prefill flags. A clean checkout still needs the compatible upstream tree and custom runtime libraries, role-specific link targets and service orchestration, the matching hub client and the full front/draft checkpoint parser and controller. See the [helper build and vocabulary](../helper.md) and [direct expert loader](../direct-owner.md). The workers use relative paths and controller-provided environment variables. The benchmark fixtures are separate from the model. The full clean build and three-node launch are unverified.

See the [preparation guide](../preparation.md) for native FP8, BF16 and DSpark. Use [prepare_experts.py](../prepare_experts.py) for native rows and TP3 subsets. For a loader reading directly from the verified original shard, run the following from the repository root. It writes the layer offset map to a fresh file. Repeat for the layers assigned to that loader. See source430.hpp for the expected runtime layout.

~~~bash
python3 runtime/index_experts.py "$SNAPSHOT" ./source430 --layer 24
~~~

## Attribution

The prefill and related HIP work incorporates modifications to Strix Halo Engine Lab. The modified files identify the Warmind build or changes. The upstream [Apache 2.0 license](LICENSE) and [Strix Trellis license](strix-trellis-Apache-2.0.txt) accompany the source. Model weights remain a separate download under their own terms.
