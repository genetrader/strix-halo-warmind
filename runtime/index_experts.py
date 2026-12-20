"""Build native430 byte offsets from an already verified Warmind 1214 snapshot."""
import argparse
import json
from pathlib import Path
import struct


def build(root, out, layer):
    if not 20 <= layer < 40:
        raise ValueError("Expected layer 20 through 39")
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    src = root / f"model-{layer+3:05}-of-00048.safetensors"
    size = src.stat().st_size
    with src.open("rb") as f:
        length, = struct.unpack("<Q", f.read(8))
        if length > 100_000_000:
            raise ValueError("Unexpected header size")
        header = json.loads(f.read(length))
        base = f.tell()
    meta = bytearray(struct.pack("<QQ", layer, size))
    for k in ("w1", "w3", "w2"):
        rows, blocks = (5120, 72) if k == "w2" else (2304, 160)
        for i in range(384):
            for field, dtype, width in (("weight", "I8", 16), ("scale", "F8_E8M0", 1)):
                name = f"layers.{layer}.ffn.experts.{i}.{k}.{field}"
                t = header[name]
                a, b = t["data_offsets"]
                if (t["dtype"] != dtype or t["shape"] != [rows, blocks * width]
                        or index[name] != src.name or not 0 <= a < b <= size - base
                        or b - a != rows * blocks * width):
                    raise ValueError(name)
                meta.extend(struct.pack("<Q", base+a))
    out.mkdir(exist_ok=True, parents=True)
    path = out / f"layer{layer}"
    with path.open("xb") as f:
        f.write(meta)
    print(path, len(meta))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--layer", type=int, required=True)
    a = p.parse_args()
    build(a.snapshot, a.output, a.layer)
