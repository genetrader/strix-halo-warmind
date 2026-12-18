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
