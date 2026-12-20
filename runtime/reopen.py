"""Reopen an immutable TP3 cache only after checking every rank against trusted metadata."""
import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from .kv_bridge import Catalog, Prefix, length, transform, sha


def read_exact(path, size=None):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Missing local cache file {path.name}")
    if size is not None and path.stat().st_size != size:
        raise ValueError(f"Wrong length for {path.name}")
    return path.read_bytes()


def verify_local(root, rank, entries):
    entries = tuple(entries)
    if type(rank) is not int or rank not in range(3) or not entries:
        raise ValueError("Expected a rank and a nonempty checkpoint list")
    root = Path(root)
    Catalog(entries)
    last = base = None
    for item in entries:
        identity = item.parent, item.start, item.prefix_hash
        if identity != last:
            base = read_exact(root / (item.path + ".tail"), 894 * item.start + 38 * 128 * 528)
            if sha(base) != item.prefix_hash:
                raise ValueError("Shared history mismatch")
            last = identity
        delta = read_exact(root / item.part(rank), item.delta_size)
        h = hashlib.sha256()
        i = j = 0
        for side in ("left", "right"):
            n, _, m = length(side, item.start, item.end)
            segment = transform(side, memoryview(base)[i:i+n], memoryview(delta)[j:j+m],
                                item.start, item.end, restore=True)
            if side == "left" and sha(segment[:4 * item.end]) != item.key:
                raise ValueError("Token history mismatch")
            h.update(segment)
            del segment
            i += n
            j += m
        if i != len(base) or j != len(delta) or h.hexdigest() != item.merged_hash:
            raise ValueError("Reconstructed cache mismatch")
        stem = "job453-" + item.key
        if read_exact(root / (stem + ".len521"), 2) != b"1\n":
            raise ValueError("Invalid initial window marker")
        if rank == 0 and sha(read_exact(root / f"{stem}.{item.end}")) != item.front_hash:
            raise ValueError("Front checkpoint mismatch")
        if rank == 1 and sha(read_exact(root / (stem + ".draft708"))) != item.draft_hash:
            raise ValueError("Draft checkpoint mismatch")
    return rank, descriptor(entries)


def descriptor(entries):
    return sha(b"".join((json.dumps(asdict(p), sort_keys=True) + "\n").encode() for p in entries))


def reopen(entries, receipts):
    entries = tuple(entries)
    expected = descriptor(entries)
    checks = {}
    for rank, digest in receipts:
        if type(rank) is not int or rank in checks or rank not in range(3):
            raise ValueError("Expected exactly three distinct ranks")
        checks[rank] = digest
    if not entries or checks != {i: expected for i in range(3)}:
        raise ValueError("All three ranks must verify the same ordered checkpoints")
    return Catalog(entries)


def save(path, entries, receipts):
    entries = tuple(entries)
    reopen(entries, receipts)
    path = Path(path)
    with TemporaryDirectory(dir=path.parent) as tmp:
        part = Path(tmp) / "catalog"
        with part.open("xb") as f:
            for p in entries:
                f.write((json.dumps(asdict(p), sort_keys=True) + "\n").encode())
            f.flush()
            os.fsync(f.fileno())
        os.chmod(part, 0o600)
        os.link(part, path)


def load(path):
    entries = tuple(Prefix(**json.loads(s)) for s in Path(path).read_bytes().splitlines())
    if not entries:
        raise ValueError("Empty cache")
    Catalog(entries)
    return entries


def main():
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("catalog", type=Path)
    p.add_argument("rank", type=int, choices=range(3))
    p.add_argument("root", type=Path, help="Directory containing this rank's immutable files")
    args = p.parse_args()
    entries = load(args.catalog)
    print(json.dumps(verify_local(args.root, args.rank, entries)))


if __name__ == "__main__":
    main()
