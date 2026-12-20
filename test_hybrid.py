"""Offline checks. No model, GPU or network required."""
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from runtime import kv_bridge as kv
from runtime import prepare_experts as prep


class Handoff(unittest.TestCase):
    def test_router(self):
        ids = list(range(1200))
        def entry(end):
            digest = hashlib.sha256(kv.pack(ids[:end])).hexdigest()
            return kv.Prefix(kv.FORMAT, 1024, end, digest, "0"*64, 1, *(["1"*64]*4))
        a, b = entry(1025), entry(1153)
        catalog = kv.Catalog([b, a])
        self.assertEqual(catalog.lookup(kv.pack(ids)), (b, tuple(ids[b.end:])))
        ids[1100] += 1
        self.assertEqual(catalog.lookup(kv.pack(ids))[0], a)
        ids[0] += 1
        self.assertIsNone(catalog.lookup(kv.pack(ids)))

    def test_incremental_rows(self):
        for side in ("left", "right"):
            for end in (1025, 1088, 1409):
                base, target = bytearray(), bytearray()
                for n, m, ring in kv.fields(side, 1024, end):
                    base.extend(b"a" * n)
                    target.extend(b"b" * m if ring else b"a" * n + b"b" * (m-n))
                delta = kv.transform(side, base, target, 1024, end, restore=False)
                self.assertEqual(kv.transform(side, base, delta, 1024, end, restore=True), target)
                with self.assertRaises(ValueError):
                    kv.transform(side, base, delta[:-1], 1024, end, restore=True)
                base[-1 if side == "left" else kv.RING*4] ^= 1
                if side == "left":
                    base[0] ^= 1
                with self.assertRaises(ValueError):
                    kv.transform(side, base, target, 1024, end, restore=False)

    def test_measurements(self):
        data = json.loads((Path(__file__).parent / "runtime/results-1454.json").read_text())
        rates = {k:round(n/t, 2) for k,(n,t) in data["rates"].items()}
        self.assertEqual(rates, dict(cold=1066.61, short_solo=50.74, short_three=67.72,
                                     long_solo=37.80, long_three=57.31))
        d = data["delta"]
        for key, index in (("full_bytes",1), ("changed_bytes",2)):
            sizes = [kv.length(side, d["base_tokens"], d["checkpoint_tokens"])[index]
                     for side in ("left", "left", "right")]
            self.assertEqual(sum(sizes), d[key])

    def test_overlap(self):
        from contextlib import nullcontext
        from runtime.overlap import overlap
        from threading import Event
        from dataclasses import replace

        owner_ready = Event()
        ids = list(range(1200))
        def convert(end):
            self.assertTrue(owner_ready.wait(5))
            digest = hashlib.sha256(kv.pack(ids[:end])).hexdigest()
            return kv.Prefix(kv.FORMAT, 1024, end, digest, "0"*64, 1, *(["1"*64]*4))

        def load():
            owner_ready.set()
            return nullcontext("owner")

        def dispatch(owner, jobs):
            self.assertEqual(owner, "owner")
            return [(prefix.end, len(tail)) for prefix, tail in jobs]

        changed = ids.copy()
        changed[1100] += 1
        out, _ = overlap(convert, load, dispatch, [1025, 1153], [ids, changed])
        self.assertEqual(out, [(1153, 47), (1025, 175)])
        with self.assertRaises(ValueError):
            overlap(lambda n: replace(convert(n), parent=str(n%10)*64), load,
                    dispatch, [1025, 1153], [ids])
        with self.assertRaises(ValueError):
            overlap(convert, load, dispatch, [1025], [[0]*1200])

    def test_1459(self):
        data = json.loads((Path(__file__).parent / "runtime/results-1459.json").read_text())
        rates = {k:round(n/t, 2) for k,(n,t) in data["rates"].items()}
        self.assertEqual(rates, dict(cold=1067.54, short_solo=50.94, short_three=70.99,
                                     long_solo=38.14, long_three=57.39))

    def test_row_coverage(self):
        totals = [0,0,0]
        for name, _ in prep.PROJECTIONS:
            bounds = [prep.span(name, i) for i in range(3)]
            self.assertEqual(bounds[0][0], 0)
            self.assertEqual(bounds[-1][1], prep.EXPERT_BYTES)
            for i,(lo,hi) in enumerate(bounds):
                if i:
                    self.assertEqual(lo, bounds[i-1][1])
                totals[i] += (hi-lo)*384
        self.assertEqual(totals, [2506752000,2205941760,2506752000])

    @unittest.skipUnless(any(shutil.which(x) for x in ("cc","gcc","clang")), "requires a C compiler")
    def test_scale_and_nibbles(self):
        with tempfile.TemporaryDirectory() as tmp:
            lib = prep.build(tmp)
            weights = bytes(range(256))
            scales = bytes(range(16))
            packed = prep.pack(lib, weights, scales)
            self.assertEqual(packed[::17], scales)
            for i in range(16):
                low = weights[i*16:i*16+8]
                high = weights[i*16+8:i*16+16]
                expected = bytes(z for a,b in zip(low, high)
                                 for z in ((a&15) | ((b&15)<<4), (a>>4) | (b&240)))
                self.assertEqual(packed[i*17+1:i*17+17], expected)


if __name__ == "__main__":
    unittest.main()
