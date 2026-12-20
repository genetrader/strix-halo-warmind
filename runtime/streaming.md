# Streaming from a verified prefix

Trial 1475 tested whether a follow-up can reuse a slot while two other clients keep generating. Three Strix Halo machines resumed saved checkpoints and ran the native TP3 decoder. Two coding requests started first. A third joined, generated one token and returned as a fourth HTTP request with that token appended. The returning request reused 182 of its 183 suffix tokens after a shared 261,633-token prefix. Both original clients were still active.

The four requests produced 288 tokens in 59 windows over 12.156 seconds including client preparation, replay and drain, with workers already loaded. All three assembled answers matched uninterrupted solo runs in token IDs and streamed text. Across retrieval and coding, 1,762 position records matched the solo reference including hidden hashes and greedy results. This tests correctness under staggered arrivals. It does not measure peak active decode or cold prefill.

## Try the protocol

Run `python -m unittest -v test_streaming` from the checkout. The [test](../test_streaming.py) uses a deterministic CPU worker and covers admission, reuse, cancellation and cache misses. The lab used an instrumented controller. This export bounds its diagnostic history and discards completed request records. A fresh GPU deployment from this checkout remains unverified.

## Bind a controller

The [scheduler](batching.py) and [HTTP adapter](streaming.py) require a running three-slot worker. The example runs inside your controller process after loading the model and verifying checkpoint files on all ranks.

~~~python
from contextlib import closing
from http.client import HTTPConnection
import json
from runtime.streaming import Completions

with closing(Completions(worker, bindings, tokenizer)) as api:
    with closing(HTTPConnection(*api.http.server_address, timeout=550)) as conn:
        body = dict(model="warmind-tp3", prompt=full_prompt_ids,
                    temperature=0, max_tokens=96, stream=True)
        conn.request("POST", "/v1/completions", json.dumps(body),
                     {"Authorization": "Bearer " + api.secret,
                      "Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(response.status)
        for line in response:
            if line.strip() == b"data: [DONE]":
                break
            if line.startswith(b"data: "):
                print(json.loads(line[6:])["choices"][0]["text"], end="", flush=True)
        else:
            raise RuntimeError("incomplete stream")
~~~

* Supply verified Prefix objects from [kv_bridge.py](kv_bridge.py). The tokenizer encodes bytes to IDs and decodes IDs to bytes. Send the entire updated prompt as text or IDs. Include exactly the five request fields shown. Leave five tokens beyond prompt plus output for speculative verification within 262,144 positions.
* Start at worker.seq zero or pass a synchronized scheduler with the same sequence and loaded bindings. Mirror group819 and delta820 operations on the ranks at identical window boundaries. The scheduler sets inputs and bounds per slot and calls worker.paired(keys, positions, tickets, active_count=...). Advance seq once and return emit0, next0, keep0 and corresponding fields for slots 1 and 2. See the test worker for the response shape. The adapter alone cannot launch the lab GPU processes.
* The server uses a random loopback port and per-instance bearer secret. Up to five requests can be admitted with three active slots. Excess requests receive HTTP 429. Disconnecting signals cancellation. Close the adapter to drain work.
* HTTP 409 means the controller needs a matching checkpoint with 1?1,536 suffix tokens. Run prefill separately for misses. Slot reuse is opportunistic. Only saved checkpoints survive a restart. This endpoint does not create checkpoints or implement chat completions.
