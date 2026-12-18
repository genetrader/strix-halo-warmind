"""Offline protocol and throughput tests. Run python3 -m unittest."""
import contextlib
import io
import json
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import bench


class ClientTests(TestCase):
    def test_concurrency_includes_drain(self):
        self.assertEqual(bench.rate([(0, 3), (1, 4), (2, 5)]), 153)
        with self.assertRaises(ValueError):
            bench.rate([(0, 1), (1, 2)])

    def test_cache(self):
        with self.assertRaises(ValueError):
            bench.check_cold({"prompt_tokens": 10, "prompt_tokens_details": {"cached_tokens": 1}})

    def test_retrieval(self):
        data = {"usage": {"prompt_tokens": 262066, "prompt_tokens_details": {"cached_tokens": 0}},
                "choices": [{"message": {"content": "RY-6392"}}], "strix": {"prefill_ms": 254750}}
        output = io.StringIO()
        with patch.object(bench, "request", return_value=io.StringIO(json.dumps(data))):
            with contextlib.redirect_stdout(output):
                bench.prefill(SimpleNamespace(mode="retrieval"))
        self.assertAlmostEqual(json.loads(output.getvalue())["tokens_per_second"], 262066 / 254.75)

    def test_stream(self):
        events = [
            {"choices": [{"delta": {"reasoning_content": "first"}}]},
            {"choices": [{"delta": {"content": "second"}}]},
            {"usage": {"prompt_tokens": 10, "completion_tokens": 256,
                       "prompt_tokens_details": {"cached_tokens": 0}}},
        ]
        raw = "".join("data: " + json.dumps(event) + "\n" for event in events)
        with patch.object(bench, "request", return_value=io.BytesIO(raw.encode())):
            with self.assertRaises(ValueError):
                bench.stream_one(None, "")
        with patch.object(bench, "request", return_value=io.BytesIO((raw + "data: [DONE]\n").encode())):
            with patch.object(bench, "monotonic", side_effect=[1, 2]):
                self.assertEqual(bench.stream_one(None, ""),
                                 (1, 2, bench.hashlib.sha256(b"firstsecond").hexdigest()))
