# Pipeline prefill budget

The target allows 682.67 ms per 1,024 new tokens in each stage before startup and final blocks. These stages run concurrently. The front column divides mean compute time for 4,096-token blocks by four. The downstream columns cover 1,024-token blocks after the first four. Downstream compute includes peer waits, and total excludes idle time. The percentages indicate minimum time reductions for the measured steady-state samples, assuming unchanged work.

|Trial|Workload|Front compute ms|Downstream compute ms|Downstream total ms|Front reduction %|Downstream reduction %|
|---|---|---:|---:|---:|---:|---:|
|933|Python|1000.68|925.22|1027.97|31.78|33.59|
|933|Retrieval|935.78|802.21|903.52|27.05|24.44|
|964|Python|1002.07|936.23|1039.36|31.87|34.32|
|964|Retrieval|936.88|803.72|905.54|27.13|24.61|

## Why 1,000 tokens/s has been hard to improve

Trial 973 grouped the front output projections over 64 and 128 rows and both downstream projections over 128 rows. In an isolated replay the two front projections took about 2% less time each. Together that saved 17 ms on a 3,976 ms front block. Across all three machines the cold Python prompt moved from 888.48 to 889.35 tokens/s. All eight sampled output hashes matched. The change was too small to recommend. The front averaged 1,000.64 ms per 1,024 tokens and the downstream stage averaged 1,028.42 ms across 67 later full blocks. Improving one stage alone leaves the other limiting throughput.

### Attention experiments

Trials 974 and 975 replayed 1,024 queries in 32-row tiles with 64 heads on the front M5. The indexed test used synthetic history with 496 to 512 selected entries. Times are medians across six passes with alternating order, including the window write. Each pass compared packed output codes, scales and sums against the default. All 192 comparisons including controls matched. These checks cover the packed representation on these inputs only.

|Trial 975 setting|Local ms|Indexed ms|
|---|---:|---:|
|Four heads per wave, default|3.877|11.944|
|Four heads, wave cap off|3.795|12.676|
|Two heads, default tile setting|4.235|16.485|
|One head, default tile setting|4.914|21.952|

Keep the default. Removing the cap helped local attention by about 2% in both experiments and slowed indexed attention by about 6%. No end-to-end speedup has been established for these changes.

## Combining expert batches while splitting projections

On the same 75,785-token cold Python input, trial 987 processed 2,048 rows together in the two downstream workers. It split the query B, output A and output B projections into two calls of 1,024 rows each, with the packed FP8 cache enabled on both workers. Expert processing retained the full 2,048 rows. Both workers loaded 27 packed projections each. All eight sampled output hashes matched trial 933.

| Trial | Downstream rows | Projection rows | Packed cache | Cold tokens/s | Worker ms per 1,024 excluding idle | Front ms per 4,096 between starts |
|---|---:|---:|---|---:|---:|---:|
| 933 | 1,024 | 1,024 | On | 888.48 | 1,024.49 | 4,081.08 |
| 986 | 2,048 | 2,048 | Off | 846.84 | 1,090.91 | 4,206.36 |
| 987 | 2,048 | 1,024 | On | 892.68 | 964.68 | 4,092.44 |

These samples cover positions 2,049 through 71,680. With one cold run per configuration, the 0.47% difference between 933 and 987 is too small to establish a repeatable improvement. The front still needed about four seconds of compute for each 4,096 tokens. Trials 986 and 987 changed both projection width in rows and cache use, so their effects cannot be separated here.

This is an engine change. The 933 launch arguments alone cannot enable it. The experimental build widens prefill routing storage and the rolling attention buffer, keeps the serialized cache layout, and splits compression and window writes. It handles larger pipeline messages and permits 64 MiB worker exchanges. The minimum available memory excluding free CMA on the second worker was 2.63 GiB in trial 987. Keep 933 as the reference until the wider build passes long-context retrieval, cache persistence and concurrent decode tests.

## Reusing repeated queries and worker memory

Trial 990 added layer-zero query reuse to 987. On each full front block the engine computed the projection once per distinct token and restored the row order. The 17 blocks averaged 726 distinct tokens per 4,096 rows. Front compute fell from 3,985.76 to 3,970.05 ms per block. This only saved about 16 ms of a four-second stage.

Trial 991 kept that front stage. Each worker reused attention output memory for index scores and selection keys before attention wrote its output. The query buffer then held the compressed output projection. Index preparation scratch covered only 128 rows at a time. These changes rely on the operations executing in order on the same GPU stream. The weights retained their native mixed precision.

| Trial | Cold Python prefill | Solo decode | Two streams total | Three streams total | Minimum available memory excluding free CMA on M5-2 |
|---|---:|---:|---:|---:|---:|
| 933 reference | 888.48 | 39.60 | 48.65 | 50.48 | — |
| 990 | 895.64 | 39.62 | 48.08 | 50.32 | 2.43 GiB |
| 991 | 895.63 | 39.64 | 48.20 | 50.42 | 2.84 GiB |

Rates are tokens/s. Each trial used the same 75,785-token uncached Python prompt and separate 256-token coding requests. Solo averages three requests per pass. Concurrent rates cover the earliest first output through the last stream finishing. Trial 933 averaged two decode passes. Trials 990 and 991 each ran one pass and matched all eight sampled Python hashes and eight coding outputs.

The latest two trials had essentially identical prefill rates. The observed memory margin increased by 0.41 GiB, including any variation in system load. Neither trial measured 262,066-token retrieval or persistence across restarts. Trial 933 remains the reference for those workloads.

## Long-context validation and transfer buffers

Trial 992 used the same binaries as 991. The 262,066-token retrieval prompt contained repeated filler and returned the correct code after 254.50 seconds of cold prefill. All three follow-ups reused 261,633 tokens each. The same three requests reused that prefix again after the workers restarted on the older service build. Each answer matched across the restart. This tests reuse of a shared prefix and three short branches. It does not measure sustained long-context coding throughput.

| Trial | Cold retrieval | Cold Python | Solo | Two total | Three total |
|---|---:|---:|---:|---:|---:|
| 933 | 1,028.72 | 888.48 | 39.60 | 48.65 | 50.48 |
| 992 | 1,029.73 | 894.97 | 39.57 | 48.46 | 50.55 |
| 993 | Untested | 903.13 | 39.51 | 48.14 | 50.60 |

All rates are tokens/s. Trials 933 and 992 each averaged two coding passes. Trial 993 ran one pass. In 992 all 16 output hashes matched. A separate staggered test admitted a fourth request after the third finished. Its first event arrived in 0.93 seconds while two older requests were still generating.

The first 16 full retrieval blocks in 992 saved 29 ms of front compute per block versus 933. Preparing the data for transfer took 34 ms longer. The transfer pool still expected 1,024 rows and rejected the larger 2,048-row requests.

Trial 993 changed the front to retain two 160 MiB buffers. Each holds 2,048 rows of four 5,120-element FP32 streams. Return a buffer to the pool only after its socket write completes. Overwrite it fully and synchronize the GPU copy before reading it. The front also allocated the top-k payload once and copied each row of indices contiguously after its count, preserving the little-endian wire format. The serialization check passed 36 byte comparisons. These changes require a custom build.

The front reused buffers 32 times across the 17 full Python blocks. Average export time fell from 104.23 to 41.52 ms per 4,096 tokens, with savings on all 17 blocks. The full Python prompt finished 0.76 seconds sooner. All eight sampled Python hashes and eight coding outputs matched. A repeat is needed to estimate the end-to-end gain.


## Trial 994

The binaries from trial 993 were tested on the full sequence of workloads. All rates are tokens/s. Decode averages two coding passes, one before and one after long retrieval. The three-stream column is aggregate throughput including drain.

| Trial | Cold retrieval | Cold Python | Solo | Two total | Three total |
|---|---:|---:|---:|---:|---:|
| 992 | 1,029.73 | 894.97 | 39.57 | 48.46 | 50.55 |
| 994 | 1,041.75 | 903.60 | 39.56 | 48.48 | 50.40 |
| Target | 1,500 | 1,500 | 50 | — | 75 |

The 262,066-token cold retrieval returned the expected code in 251.56 seconds of prefill, 2.94 seconds faster than 992. The repeated filler words were reordered to avoid a prefix cache hit. Each build had one long run. Across two cold Python runs per build, prefill increased from 895.30 to 903.37 tokens/s. Front export time fell from 104.40 to 40.75 ms per full block. Decode stayed close to the previous range.

All 16 coding outputs and eight sampled Python hashes matched the reference. In a staggered test a fourth request joined two ongoing streams, with its first event after 0.93 seconds. Each of three retrieval follow-ups reused 261,633 tokens, both before and after restarting the workers on the older service build. All three answers matched across the restart. This checks specific workloads and cache compatibility. It does not establish general model quality or a 50-token/s rate at 262K context.
