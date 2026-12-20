import tempfile
from pathlib import Path
import unittest

from runtime import owner_inputs, fetch_vocab


class DirectInputs(unittest.TestCase):
    def test_layers(self):
        for rank in range(3):
            plan = list(owner_inputs.plan(rank))
            self.assertEqual([row[0] for row in plan], list(range(2, 40)))
            self.assertEqual([row[2] for row in plan[:3]], ["expert369", "expert373", "expert377_4"])
            self.assertEqual(sum(row[1] == "index" for row in plan), 16 if rank == 0 else 0)
            self.assertEqual(sum(row[1] == "native" for row in plan), 9 if rank == 0 else 0)

    def test_rank_sizes(self):
        for rank, total in enumerate((95256576000, 83825786880, 95256576000)):
            _, size = next(owner_inputs.inventory(Path("."), rank))
            self.assertEqual(size * 38, total)

    def test_vocab_conflict(self):
        manifest = fetch_vocab.entries()
        self.assertEqual(len(manifest), 28)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "vocab").mkdir()
            name = "vocab/core48k.bin"
            (root / name).write_bytes(b"local")
            with self.assertRaises(ValueError):
                fetch_vocab.fetch(root, name, manifest[name])
            self.assertEqual((root / name).read_bytes(), b"local")

    def test_front_bank(self):
        from runtime.helper_inputs import split
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)
            paths = [src / f"blk.39.ffn_{kind}_exps.weight" for kind in ("gate", "up", "down")]
            for i, path in enumerate(paths):
                path.write_bytes(bytes(range(i, i+16)))
            dst = src / "out"
            split(src, dst, 8)
            for path in paths:
                self.assertEqual(b"".join((dst / f"part{j}" / path.name).read_bytes()
                                          for j in range(2)), path.read_bytes())
            with self.assertRaises(FileExistsError):
                split(src, dst, 8)
