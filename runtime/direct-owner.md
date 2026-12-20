# TP3 expert inputs and direct loader

Use a verified [Warmind snapshot](preparation.md) on Linux. The direct owner loads the same 114 matrices per rank as the original owner. It exports each GPU allocation as a HIP IPC handle for a decoder **on the same host**. USB4 connects the three ranks. No model weights cross USB4 during this step.

## Prepare one rank on each machine

Use rank 0 on the front, rank 1 on the hub and rank 2 on the peer. Run the commands on each host with its own RANK value. The first command prints a plan. The second creates a fresh directory. Preparing all layers is expensive. Keep the original shards available on rank 0 since source430 relies on them.

~~~bash
export RANK=0
export OWNER=/path/to/new-owner-inputs
python3 runtime/owner_inputs.py "$RANK" "$OWNER"
python3 runtime/owner_inputs.py "$RANK" "$OWNER" --prepare "$SNAPSHOT"
python3 runtime/owner_inputs.py "$RANK" "$OWNER" --check
~~~

| Rank | Inputs | Expert memory in bytes |
|---|---|---:|
| 0 | Shards 2?14, full native 15?23, original shards plus offsets 24?39 | 95,256,576,000 |
| 1 | Rank 1 slices for 2?39 | 83,825,786,880 |
| 2 | Rank 2 slices for 2?39 | 95,256,576,000 |

The first rank writes about 98 GB of derived files plus links to the originals. Other ranks write about 84 and 95 GB. Leave room for the OS, context, draft and other weights. The input checker compares sizes and index headers. It cannot prove that an arbitrary input has the right content.

## Build and controller protocol

~~~bash
export ROCM_PATH=/opt/rocm
"$ROCM_PATH/lib/llvm/bin/clang++" -std=c++20 -O3 -march=znver5 -pthread \
  -D__HIP_PLATFORM_AMD__ -I"$ROCM_PATH/include" -L"$ROCM_PATH/lib" \
  runtime/hip/direct_owner.cpp -lamdhip64 -o direct-owner
~~~

The controller starts one owner per rank with arguments RANK 512 0 20 from a subdirectory of OWNER. The final three arguments preserve the existing worker interface. Set SHARE1184 to an unused file path in a private local directory and use umask 077. The process prints ready at initialization. Wait for parked1184 and the expected byte count on every rank before starting the decoders. Keep stdin open. Use the same manifest path for the local decoder. Wait for decoder release and exit before sending the owner a line containing stop. Reusing handles across process restarts is invalid.

This loader only replaces the initial weight-loading phase of the cold-prefill-to-TP3 hybrid. Retain [the original owner](hip/shared1383-773.hip) for batched TP3 prompt processing. The controller, checkpoint transfer and decoder still have to run separately.
