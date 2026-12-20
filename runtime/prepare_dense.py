"""Extract native FP8 projections, scales and the BF16 output head without requantizing."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile

INDEX = "model.safetensors.index.json"
PROJECTIONS = (
    "attn.wq_a", "attn.wq_b", "attn.wkv", "attn.wo_a", "attn.wo_b",
    "ffn.shared_experts.w1", "ffn.shared_experts.w2", "ffn.shared_experts.w3",
)


def plan(root):
    source = json.loads((root / INDEX).read_bytes())["weight_map"]
    groups = {}
    for layer in range(40):
        names = [f"layers.{layer}.{proj}.{field}" for proj in PROJECTIONS
                 for field in ("weight", "scale")]
        shard = f"model-{layer+3:05}-of-00048.safetensors"
        if any(source[key] != shard for key in names):
            raise ValueError(f"Unexpected source for layer {layer}")
        groups[shard] = names
    head = source["head.weight"]
    if head != "model-00043-of-00048.safetensors":
        raise ValueError("Wrong BF16 head shard")
    return groups, head


def index_bytes(groups):
    return json.dumps({"weight_map": {k: name for name, keys in groups.items()
                                     for k in keys}}).encode()


def header(f):
    n, = struct.unpack("<Q", f.read(8))
    if n > 4_000_000:
        raise ValueError("Unexpected safetensors header length")
    return json.loads(f.read(n)), 8 + n


def extract(src, dest, keys):
    head = keys == ["head.weight"]
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    with src.open("rb") as f:
        h, start = header(f)
        end = os.fstat(f.fileno()).st_size - start
        subset = {}
        size = 0
        for key in keys:
            v = h[key]
            a, b = v["data_offsets"]
            rows, cols = v["shape"]
            scale = key.endswith(".scale")
            kind = "BF16" if head else ("F8_E8M0" if scale else "F8_E4M3")
            if (v["dtype"] != kind or min(rows, cols) <= 0 or not 0 <= a < b <= end
                    or b-a != rows*cols*(2 if head else 1)):
                raise ValueError(f"Wrong tensor type or bounds for {key}")
            if head and (rows, cols) != (129280, 5120):
                raise ValueError("Unexpected head dimensions")
            if scale and h[key[:-5]+"weight"]["shape"] != [32*rows, 32*cols]:
                raise ValueError(f"Scale grid mismatch for {key}")
            subset[key] = {**v, "data_offsets": [size, size+b-a]}
            size += b-a
        raw = json.dumps(subset, separators=(",", ":")).encode()
        raw += b" " * ((-len(raw)-8) % 64)
        prefix = b"" if head else struct.pack("<Q", len(raw)) + raw
        expected = hashlib.sha256(prefix)
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            stage = Path(tmp) / "output"
            with stage.open("xb") as out:
                out.write(prefix)
                for key in keys:
                    a, b = h[key]["data_offsets"]
                    f.seek(start+a)
                    while a < b:
                        data = f.read(min(4194304, b-a))
                        if not data:
                            raise EOFError(key)
                        out.write(data)
                        expected.update(data)
                        a += len(data)
            with stage.open("rb") as check:
                if not head and header(check) != (subset, len(prefix)):
                    raise ValueError("Repacked header mismatch")
                check.seek(0)
                if hashlib.file_digest(check, "sha256").digest() != expected.digest():
                    raise ValueError("Output digest mismatch")
            os.link(stage, dest)
    return expected.hexdigest()


def prepare(root, out):
    groups, head = plan(root)
    fp8 = out / "wm-fp8"
    fp8.mkdir(parents=True, exist_ok=False)
    if (out / "head.bf16").exists():
        raise FileExistsError(out / "head.bf16")
    for name, keys in groups.items():
        print(extract(root / name, fp8 / name, keys), "wm-fp8/" + name, flush=True)
    print(extract(root / head, out / "head.bf16", ["head.weight"]), "head.bf16", flush=True)
    with (fp8 / INDEX).open("xb") as f:
        f.write(index_bytes(groups))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.snapshot, args.output)
