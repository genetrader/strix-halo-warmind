import hashlib
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from runtime import prepare_engram as rows, prepare_view as view


class ViewTests(unittest.TestCase):
    def test_interleave(self):
        a, b = bytes(range(256)), bytes(256)
        scales = bytes(range(16))
        self.assertEqual(rows.pack(a + b, scales), a + scales[:8] + b + scales[8:])
        with self.assertRaises(ValueError):
            rows.pack(a, scales)

    def test_header_validation(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp) / "invalid"
            p.write_bytes(b"GGUF")
            with self.assertRaises(ValueError):
                view.header(p, {"source": "invalid"})

    def test_stream_integrity(self):
        out = io.BytesIO()
        view.write_checked(out, 7, [b"ab", b"c"], hashlib.sha256(b"abc").hexdigest())
        self.assertEqual(out.getvalue(), bytes(7) + b"abc")
        with self.assertRaises(ValueError):
            view.write_checked(None, 0, [b"abc"], "bad")

    def test_sparse_extents(self):
        meta = json.loads((view.HERE / "view-layout.json").read_bytes())
        self.assertEqual(len(meta["tensors"]), 603)
        spans = [(0, view.HEADER), (meta["head"][2], 703283200)]
        for _, n, offset, digest in rows.TABLES.values():
            spans.append((offset, 264 * n))
        for key, dims, kind, offset, digest in meta["tensors"].values():
            self.assertIn(kind, (0, 1))
            self.assertEqual(len(bytes.fromhex(digest)), 32)
            spans.append((offset, math.prod(dims) * (2 if kind else 4)))
        end = extents = 0
        for start, size in sorted(spans):
            self.assertGreaterEqual(start, end)
            if not end or start // 4096 > (end + 4095) // 4096:
                extents += 1
            end = start + size
        self.assertLessEqual(end, view.SIZE)
        self.assertEqual(extents, 451)
