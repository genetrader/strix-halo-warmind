# Trial 1462 · verify more draft candidates at long context

Start with [the 1459 hybrid](hybrid-1459.md). Keep build 1132, the cache handoff, TP3 target, weights and greedy acceptance unchanged. The current decoder already includes this change. To reproduce it from the older [shared1452-1149.hip](https://github.com/genetrader/strix-halo-warmind/blob/637e076cad3548c9dda4b024745414a5f803dacb/runtime/hip/shared1452-1149.hip), replace the single line `if(k==0||survival>=0.15)proposal[j]++;` with the following before rebuilding the decoder on all ranks.

~~~cpp
const double minimum1462=begins[j]>=131072 ? 0.05 : 0.15;
if(k==0||survival>=minimum1462)proposal[j]++;
~~~

This allows more candidates through to target verification once a request reaches 131,072 tokens. The target still checks each proposed token. Restore the original line and rebuild to return to 1459.

| Tokens/s | 1459 | 1462 |
|---|---:|---:|
| Cold prefill, 262,066 tokens, no reuse | 1,067.54 | 1,066.86 |
| Short active solo | 50.94 | 50.70 |
| Short active three combined | 70.99 | 71.07 |
| Near 262K active solo | 38.14 | 39.74 |
| Near 262K active three combined | 57.39 | 57.77 |
| Near 262K solo including replay and drain | 16.96 | 16.96 |
| Near 262K three combined including replay and drain | 26.84 | 26.69 |

All 1,740 output IDs matched across 21 responses. The 4,292 accepted position records also matched as a multiset of position, hidden-state hash, top token and score. These checks cover this suite only.

The three long solo prompts required 63 verification windows instead of 67. Two improved and one slowed down. The two concurrent batches needed 40 windows instead of 42, but the windows took longer. Active rates pool tokens over active seconds. Wall rates include replay and drain after decoder setup. First matching retrieval after the cold stage took 140.87 seconds compared with 137.27 seconds in 1459.

Keep 1459 as the default. Repeat both configurations in alternating order and measure total time to completion before promoting this change. The next targets are 1,500 cold prefill, 50 solo and 75 combined across three streams. Report short and long contexts separately.
