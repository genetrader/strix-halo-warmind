# Pipeline prefill budget

The target allows 682.67 ms per 1,024 new tokens in each stage before startup and final blocks. These stages run concurrently. The front column divides mean compute time for 4,096-token blocks by four. The downstream columns cover 1,024-token blocks after the first four. Downstream compute includes peer waits, and total excludes idle time. The percentages indicate minimum time reductions for the measured steady-state samples, assuming unchanged work.

|Trial|Workload|Front compute ms|Downstream compute ms|Downstream total ms|Front reduction %|Downstream reduction %|
|---|---|---:|---:|---:|---:|---:|
|933|Python|1000.68|925.22|1027.97|31.78|33.59|
|933|Retrieval|935.78|802.21|903.52|27.05|24.44|
|964|Python|1002.07|936.23|1039.36|31.87|34.32|
|964|Retrieval|936.88|803.72|905.54|27.13|24.61|
