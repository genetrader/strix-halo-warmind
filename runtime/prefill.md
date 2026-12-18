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
