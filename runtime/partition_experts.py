"""Map complete native expert files into the hybrid prefill layout for one role."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

EXPERT_BYTES = 6266880


def ranges(role, layer):
    """Yield directory and half-open expert range in the original model."""
    if not 0 <= layer < 40 or role not in ("front", "hub", "peer"):
        raise ValueError("Unknown role or layer")
    if role == "front":
        if layer <= 12:
            yield "native", 0, 384
        elif layer == 39:
            yield "part0", 0, 192
            yield "part1", 192, 384
        return
    if layer < 11:
        return
    name = f"native{layer}" if layer < 16 else "native"
    hub = role == "hub"
    yield (name, 0, 192) if hub else (name, 192, 384)
    if not hub and layer >= 16:
        yield "extra", 160, 192
    folded = {16:"fold155", 17:"fold155", 18:"fold155",
              21:"fold214", 22:"fold317", 23:"fold317"}
    if layer in folded:
        yield (folded[layer], 160, 384) if hub else (folded[layer], 0, 160)


def select(directory, role, layer):
    inventory = json.loads(Path(__file__).with_name("layout.json").read_bytes())[role]
    for folder, lo, hi in ranges(role, layer):
        for proj in ("gate", "up", "down"):
            filename = f"blk.{layer}.ffn_{proj}_exps.weight"
            rel = folder + "/" + filename
            size = EXPERT_BYTES*(hi-lo)
            if inventory[rel] != size:
                raise ValueError(f"Layout mismatch for {rel}")
            yield directory / filename, rel, lo*EXPERT_BYTES, size


def copy_rows(source, dest, start, size):
    if source.stat().st_size != EXPERT_BYTES*384:
        raise ValueError(f"Expected full native rows in {source}")
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    dest.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "partial"
        digest = hashlib.sha256()
        with source.open("rb") as f, stage.open("xb") as out:
            f.seek(start)
            while size:
                block = f.read(min(size, 4194304))
                if not block:
                    raise EOFError(source)
                out.write(block)
                digest.update(block)
                size -= len(block)
        with stage.open("rb") as f:
            if hashlib.file_digest(f, "sha256").digest() != digest.digest():
                raise ValueError(f"Write verification failed for {dest}")
        os.link(stage, dest)
    return digest.hexdigest()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("role", choices=("front", "hub", "peer"))
    p.add_argument("native", type=Path, help="Full native expert files from prepare_experts.py")
    p.add_argument("output", type=Path, help="New role root, separate from the input")
    p.add_argument("--layer", type=int, required=True, choices=range(40))
    p.add_argument("--write", action="store_true", help="Write the slices. Default prints a plan.")
    a = p.parse_args()
    for source, name, offset, length in select(a.native, a.role, a.layer):
        if a.write:
            print(copy_rows(source, a.output/name, offset, length), name, flush=True)
        else:
            print(source, offset, length, a.output/name)
