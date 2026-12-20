import hashlib
import json
from pathlib import Path
import struct
import tempfile
import unittest

from runtime import prepare_dense as dense
from runtime import prepare_dspark as draft


class NativePrep(unittest.TestCase):
    def test_dense_layout_and_refusal_to_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d, "source")
            dest = Path(d, "output")
            info = {"p.scale": {"data_offsets": [0, 1], "shape": [1, 1], "dtype": "F8_E8M0"},
                    "p.weight": {"data_offsets": [1, 1025], "shape": [32, 32], "dtype": "F8_E4M3"}}
            raw = json.dumps(info).encode()
            data = bytes(range(256))*4
            src.write_bytes(struct.pack("<Q", len(raw))+raw+b"x"+data)
            sig = dense.extract(src, dest, ["p.weight", "p.scale"])
            self.assertEqual(sig, hashlib.sha256(dest.read_bytes()).hexdigest())
            with dest.open("rb") as f:
                h, pos = dense.header(f)
                self.assertEqual(pos % 64, 0)
                self.assertEqual(h["p.scale"]["data_offsets"], [1024, 1025])
                self.assertEqual(f.read(), data+b"x")
            with self.assertRaises(FileExistsError):
                dense.extract(src, dest, ["p.weight", "p.scale"])
            src.write_bytes(src.read_bytes()[:-1])
            with self.assertRaises(ValueError):
                dense.extract(src, Path(d, "broken"), ["p.weight", "p.scale"])
            self.assertFalse(Path(d, "broken").exists())

    def test_derived_index(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            mapping = {f"layers.{layer}.{p}.{k}": f"model-{layer+3:05}-of-00048.safetensors"
                       for layer in range(40) for p in dense.PROJECTIONS for k in ("weight", "scale")}
            full = dict(mapping, **{"head.weight":"model-00043-of-00048.safetensors"})
            (root / dense.INDEX).write_text(json.dumps({"weight_map":full}))
            groups, _ = dense.plan(root)
            self.assertEqual(json.loads(dense.index_bytes(groups))["weight_map"], mapping)
            self.assertEqual(len(mapping), 640)

    def test_prefill_ownership(self):
        from runtime.partition_experts import select, ranges
        layout = json.loads((Path(__file__).parent / "runtime/layout.json").read_bytes())
        for role, files in layout.items():
            expected = {k:v for k,v in files.items() if k.endswith("_exps.weight")}
            mapped = {path:size for layer in range(40)
                      for _, path, _, size in select(Path("native"), role, layer)}
            self.assertEqual(mapped, expected)
        for layer in range(11, 40):
            groups = [list(ranges(role, layer)) for role in ("hub", "peer")]
            self.assertEqual([g[0][1:] for g in groups], [(0,192), (192,384)])
            if groups[0][-1][0].startswith("fold"):
                self.assertEqual([g[-1][1:] for g in groups], [(160,384), (0,160)])
        self.assertEqual(list(ranges("front", 39)), [("part0",0,192), ("part1",192,384)])

    def test_draft_layout(self):
        root = Path(__file__).parent / "runtime"
        plan = json.loads((root / "dspark-layout.json").read_bytes())
        self.assertEqual(len(plan["tensors"]), 81)
        self.assertEqual(plan["sha256"], draft.EXPECTED)
        self.assertEqual(hashlib.sha256(draft.header(plan)).hexdigest(), "bb8e94e370da11731b12fddde3f0266597a02233fcc22596a34459b404c4fb81")
        self.assertEqual(len({x for t in plan["tensors"].values() for x in t["inputs"]}), 2401)


if __name__ == "__main__":
    unittest.main()
