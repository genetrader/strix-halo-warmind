"""Exercise the loopback wire protocol and real scheduler using a deterministic worker."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from http.client import HTTPConnection
import json
import threading
import unittest

from runtime.kv_bridge import FORMAT, Prefix, pack, sha
from runtime.streaming import Completions
from runtime.batching import ContinuousBatch

PROMPT = [65] * 1025
KEY = sha(pack(PROMPT))
EMPTY = sha(b"")
BINDING = Prefix(FORMAT, 1024, len(PROMPT), KEY, EMPTY, 1, EMPTY, EMPTY, EMPTY, EMPTY)


class Tokenizer:
    encode = staticmethod(list)
    decode = staticmethod(bytes)


class Worker:
    seq = 0

    def __init__(self):
        self.entered = threading.Event()
        self.release = threading.Event()

    def paired(self, keys, positions, tickets, active_count):
        if not self.seq:
            self.entered.set()
            if not self.release.wait(8):
                raise RuntimeError("Test client stalled")
        self.seq += 1
        response = {}
        for j, inputs in enumerate(self.inputs):
            ids = [65] * max(1, len(inputs))
            response[f"emit{j}"] = ids
            response[f"next{j}"] = ids[-1]
            response[f"keep{j}"] = len(ids)
        return response


class StreamTest(unittest.TestCase):
    def request(self, api, prompt, limit, status=200):
        body = dict(model="warmind-tp3", prompt=prompt, max_tokens=limit, temperature=0, stream=True)
        with closing(HTTPConnection(*api.http.server_address, timeout=12)) as conn:
            conn.request("POST", "/v1/completions", json.dumps(body),
                         {"Authorization": "Bearer " + api.secret})
            with closing(conn.getresponse()) as response:
                self.assertEqual(response.status, status)
                if status != 200:
                    return
                frames = [s.strip()[6:] for s in response if s.strip()]
                self.assertEqual(frames[-1], b"[DONE]")
                chunks = [json.loads(frame) for frame in frames[:-1]]
                self.assertEqual(len({item["id"] for item in chunks}), 1)
                choices = [item["choices"][0] for item in chunks]
                self.assertEqual("".join(c["text"] for c in choices), "A" * limit)
                self.assertEqual(choices[-1]["finish_reason"], "length")
                return int(chunks[0]["id"].split("-")[1])

    def test_staggered_refill(self):
        worker = Worker()
        with closing(Completions(worker, [BINDING], Tokenizer())) as api:
            with ThreadPoolExecutor(4) as pool:
                first = pool.submit(self.request, api, PROMPT + [89], 12)
                try:
                    self.assertTrue(worker.entered.wait(5))
                    arrivals = []
                    for i, n in [(90, 3), (91, 12), (92, 8)]:
                        arrivals.append(pool.submit(self.request, api, PROMPT + [i], n))
                        with api.pending.not_empty:
                            self.assertTrue(api.pending.not_empty.wait_for(
                                lambda: len(api.pending.queue) == len(arrivals), 5))
                finally:
                    worker.release.set()
                ids = {f.result() for f in [first] + arrivals}
            self.assertEqual(len(ids), 4)
            windows = [set(row) - {None} for row in api.windows]
            self.assertEqual(windows[0], {0})
            self.assertTrue(any(len(row) == 3 for row in windows))
            self.assertTrue(any(len(a) == len(b) == 3 and len(a & b) == 2
                                for a, b in zip(windows, windows[1:])))
            self.assertFalse(api.live())

    def test_followup_and_miss(self):
        worker = Worker()
        worker.release.set()
        with closing(Completions(worker, [BINDING], Tokenizer())) as api:
            self.request(api, [0, 1, 2], 5, 409)
            self.request(api, PROMPT, 5, 409)
            self.request(api, PROMPT + [65], 0, 400)
            self.assertEqual(worker.seq, 0)
            self.request(api, "A" * (len(PROMPT) + 6), 1)
            rid = self.request(api, PROMPT + [65] * 7, 4)
            self.assertEqual(api.admissions[rid][2], 6)

    def test_cancel_duplicate_queued_request(self):
        q = ContinuousBatch()
        q.begin()
        catalog = {KEY: (1025, None)}
        q.update(0, [["add", i, KEY, 12, [89], []] for i in range(2)], catalog, [])
        q.update(0, [["cancel", 1]], catalog, [])
        self.assertIs(q.queue[0], q.requests[0])
        self.assertEqual(q.requests[1].reason, "cancelled")
        self.assertEqual(len(q.queue), 1)
