"""Prepare or inspect only the expert files used by the direct TP3 owner."""
import argparse
import os
from pathlib import Path
import struct
import tempfile

if __package__:
    from . import index_experts, prepare_experts
else:
    import index_experts, prepare_experts


def plan(rank):
    if rank not in (0, 1, 2):
        raise ValueError("Rank must be 0, 1 or 2")
    for layer in range(2, 40):
        if rank == 0 and layer >= 24:
            yield layer, "index", "source430"
        elif rank == 0 and layer >= 15:
            yield layer, "native", "native404" if layer < 20 else "native429"
        else:
            folder = {2: "expert369", 3: "expert373"}.get(layer, f"expert377_{layer}")
            yield layer, "shard", folder


def inventory(root, rank):
    for layer, mode, folder in plan(rank):
        base = root / folder
        if mode == "index":
            path = base / f"layer{layer}"
            yield path, 16 + 3 * 384 * 16
            with path.open("rb") as f:
                number, size = struct.unpack("<QQ", f.read(16))
            if number != layer or size < 384 * 3 * 6266880:
                raise ValueError(path)
            yield root / f"model-{layer+3:05}-of-00048.safetensors", size
        elif mode == "native":
            for name in ("gate", "up", "down"):
                yield base / f"blk.{layer}.ffn_{name}_exps.weight", 384 * 6266880
        else:
            yield base / str(rank), 2205941760 if rank == 1 else 2506752000


def check(root, rank):
    count = 0
    for path, size in inventory(root, rank):
        if not path.is_file() or path.stat().st_size != size:
            raise ValueError(f"Missing or wrong size: {path}, expected {size}")
        count += 1
    print(f"Rank {rank}: {count} files matched by size")


def prepare(root, rank, snapshot):
    snapshot = snapshot.resolve(strict=True)
    root.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory() as tmp:
        lib = prepare_experts.build(tmp)
        for layer, mode, folder in plan(rank):
            if mode == "index":
                name = f"model-{layer+3:05}-of-00048.safetensors"
                index_experts.build(snapshot, root / folder, layer)
                os.symlink(snapshot / name, root / name)
            else:
                prepare_experts.prepare(snapshot, root / folder, layer, rank if mode == "shard" else None, lib)
    check(root, rank)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rank", type=int, choices=range(3))
    parser.add_argument("root", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--prepare", type=Path, metavar="SNAPSHOT")
    args = parser.parse_args()
    if args.check:
        check(args.root, args.rank)
    elif args.prepare:
        prepare(args.root, args.rank, args.prepare)
    else:
        for row in plan(args.rank):
            print(*row)
