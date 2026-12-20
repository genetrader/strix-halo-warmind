# Reopen a saved TP3 conversation

The cache stores a shared prefix and changed rows on each rank, the front state on rank 0 and the DSpark state on rank 1. A saved catalog contains checkpoint metadata. Keep the actual files with the catalog. They contain private prompt and model state. Use one trusted namespace per user, model revision, tokenizer and runtime layout. Do not commit a real cache.

## Verify before selecting a prefix

The converter must finish writing the files before verification. Keep them immutable during use. The verifier expects the native delta748 layout and the one-row len521 marker used for the two hybrid retrieval checkpoints. Use a trusted manifest from the matching conversion. Run on each host from the checkout root using that host's rank and local directory.

~~~bash
python3 -m runtime.reopen /private/checkpoints.jsonl 0 /private/front-state
python3 -m runtime.reopen /private/checkpoints.jsonl 1 /private/hub-state
python3 -m runtime.reopen /private/checkpoints.jsonl 2 /private/peer-state
~~~

Each command prints a JSON pair with the rank and an ordered catalog digest. Collect fresh results from the three expected processes over the controller's trusted connections. The pairs detect disagreement, but do not authenticate the workers. On a missing or corrupt file, discard the hit and use cold prefill. Do not silently substitute partial state.

~~~python
from runtime.kv_bridge import pack
from runtime.reopen import load, reopen

def select(manifest, verify_on_rank, token_ids):
    items = load(manifest)
    proofs = [verify_on_rank(rank, items) for rank in range(3)]
    catalog = reopen(items, proofs)
    result = catalog.lookup(pack(token_ids))
    if result is None:
        return None
    checkpoint, remaining_tokens = result
    return checkpoint, remaining_tokens
~~~

The application supplies verify_on_rank. It must call verify_local on each corresponding machine and return the fresh rank/digest tuple. The controller can run these calls in parallel and reuse the verified catalog while the immutable files stay mounted. Use save(path, entries, receipts) to publish a newly verified catalog at a fresh path. Always reverify after restarting the controller.

Selection compares token IDs and chooses the longest exact prefix strictly shorter than the prompt. A matching checkpoint ending at the final input token cannot be used directly because this decoder needs a suffix to process. If a prompt diverges after a shorter checkpoint, only that shorter history can be reused. The code does not accept an approximate semantic match.

This module verifies and selects existing persistent checkpoints. The live front, draft and TP3 state writers, controller and policy for retention or eviction are separate integration work.

## Trial 1470 ? three-machine restart

We reopened two saved checkpoints from earlier runs and started fresh owner and decoder processes. The reference was [trial 1466](trial-1466.md). This test skipped the entire 1132 prefill stage and did not create new checkpoints. The service controller and adapter remain lab components.

| Request | Reused tokens | Suffix tokens | First output after dispatch |
|---|---:|---:|---:|
| Cobalt | 262,017 | 49 | 40.74 s |
| Amber | 261,633 | 433 | 51.20 s |
| Emerald | 261,633 | 435 | 51.20 s |

All three ranks verified both snapshots in 0.98 s during startup. Fresh expert loading ran in parallel. Dispatch began 59.11 s after switching away from the old service. The first correct retrieval token arrived 99.85 s after the timed restart began. This excludes preflight, controller staging and stopping the previous service. The owners and decoder were cold. This timing does not describe a warm API request.

| Active decode in tokens/s | Solo | Three combined |
|---|---:|---:|
| Short control | 50.94 | 71.25 |
| Near 262K | 39.66 | 59.55 |

Including suffix replay and drain after setup, long coding throughput was 17.27 solo and 27.14 combined. All 1,740 output IDs matched the reference across 21 responses. The aligned multiset of 4,292 accepted position records matched as well. The two cache checks also rejected an early prompt mutation and fell back to the shorter checkpoint for a late mutation. A general chat service still needs automatic checkpoint publication and eviction.
