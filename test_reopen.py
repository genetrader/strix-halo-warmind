import tempfile
from pathlib import Path
import unittest
from runtime.kv_bridge import Prefix, FORMAT, length, pack, sha, transform
from runtime.reopen import load, reopen, save, verify_local


class Persist(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        a, b = 1024, 1027
        self.ids = list(range(b))
        self.raw = pack(self.ids)
        bases, parts, deltas = [], [], []
        for side in ("left", "right"):
            n, m, _ = length(side, a, b)
            old, new = bytearray(n), bytearray(m)
            if side == "left":
                old[:4*a] = self.raw[:4*a]
                new[:4*b] = self.raw
            bases.append(old)
            parts.append(new)
            deltas.append(transform(side, old, new, a, b, restore=False))
        base = b"".join(bases)
        item = self.item = Prefix(FORMAT, a, b, sha(self.raw), sha(self.raw[:4*a]), 77,
                                  sha(base), sha(b"".join(parts)), sha(b"front"), sha(b"draft"))
        (self.root / (item.path + ".tail")).write_bytes(base)
        for r in range(3):
            (self.root / item.part(r)).write_bytes(b"".join(deltas))
        stem = "job453-" + item.key
        (self.root / (stem + ".len521")).write_bytes(b"1\n")
        (self.root / f"{stem}.{b}").write_bytes(b"front")
        (self.root / (stem + ".draft708")).write_bytes(b"draft")

    def test_restart(self):
        p = self.root / "index"
        proofs = [verify_local(self.root, r, [self.item]) for r in range(3)]
        save(p, [self.item], proofs)
        with self.assertRaises(FileExistsError):
            save(p, [self.item], proofs)
        entries = load(p)
        fresh = [verify_local(self.root, r, entries) for r in range(3)]
        index = reopen(entries, [list(pair) for pair in reversed(fresh)])
        self.assertEqual(index.lookup(self.raw + pack([73])), (self.item, (73,)))
        self.assertIsNone(index.lookup(self.raw))
        self.assertIsNone(index.lookup(pack([73]) + self.raw))

    def test_disagreement(self):
        proof = verify_local(self.root, 0, [self.item])
        for receipts in ([proof] * 3, [proof], [proof, (1, proof[1]), (2, "0"*64)]):
            with self.assertRaises(ValueError):
                reopen([self.item], receipts)

    def test_corruption(self):
        for rank, name in ((2, "job453-" + self.item.key + ".len521"), (1, "job453-" + self.item.key + ".draft708"),
                           (0, "job453-" + self.item.key + ".1027"),
                           (2, self.item.part(2)), (1, self.item.path + ".tail")):
            path = self.root / name
            buf = path.read_bytes()
            path.write_bytes(buf[:-1] + bytes([buf[-1] ^ 1]))
            with self.assertRaises(ValueError):
                verify_local(self.root, rank, [self.item])
            path.write_bytes(buf)
