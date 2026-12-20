"""Build native Engram rows from the pinned 1214 snapshot, or verify without writing."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

TABLES = {
    1: (47, 384006168, 162955640832, "2f43fb99e4f0d597f8e414935731108d8673d811a9ee83e3d880a69a0dc96830"),
    14: (48, 384016682, 264333279232, "90e38ce4182a40fa0e55754e7602e4aa2ee947e584a04e06e36297e6c58fc76e"),
}


def pack(weights, scales):
    import struct
    n = len(scales) // 8
    if len(weights) != n * 256 or len(scales) != n * 8:
        raise ValueError("Incomplete rows")
    return b"".join(a + b for (a,), (b,) in zip(
        struct.iter_unpack("256s", weights), struct.iter_unpack("8s", scales)))


def offsets(f, layer, rows):
    size = int.from_bytes(f.read(8), "little")
    if not 0 < size <= 100_000_000:
        raise ValueError("Invalid safetensors header length")
    header = json.loads(f.read(size))
    values = []
    for key, width, dtype in (("weight", 256, "F8_E4M3"), ("scale", 8, "F8_E8M0")):
        entry = header[f"layers.{layer}.engram.embed.{key}"]
        start, end = entry["data_offsets"]
        if (entry["dtype"] != dtype or entry["shape"] != [rows, width] or
                start < 0 or end - start != rows * width or end + f.tell() > os.fstat(f.fileno()).st_size):
            raise ValueError(f"Wrong {key} layout")
        values.append(f.tell() + start)
    return values


def convert(root, layer, out=None, sample=None):
    shard, rows, base, expected = TABLES[layer]
    digest = hashlib.sha256()
    with (root / f"model-{shard:05}-of-00048.safetensors").open("rb") as f:
        w, s = offsets(f, layer, rows)
        def read(start, width, i, n):
            f.seek(start + width * i)
            data = f.read(width * n)
            if len(data) != width * n:
                raise EOFError("Short shard read")
            return data
        starts = range(0, rows, 65536) if sample is None else [0, rows // 2, rows - 4096]
        for i in starts:
            n = min(65536, rows - i) if sample is None else 4096
            block = pack(read(w, 256, i, n), read(s, 8, i, n))
            if sample is not None:
                sample.seek(base + 264 * i)
                if block != sample.read(len(block)):
                    raise ValueError(f"Layer {layer} mismatch at row group {i}")
            if out is not None:
                out.write(block)
            digest.update(block)
    if sample is None and digest.hexdigest() != expected:
        raise ValueError(f"Layer {layer} checksum mismatch")
    print(layer, "sample" if sample is not None else "full", digest.hexdigest(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("layer", type=int, choices=TABLES)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--sample-view", type=Path, help="Compare 3 x 4096 rows to the trial sparse view")
    mode.add_argument("--output", type=Path, help="New raw table, about 101 GB")
    args = parser.parse_args()
    if args.sample_view:
        with args.sample_view.open("rb") as view:
            convert(args.snapshot, args.layer, sample=view)
    elif args.verify:
        convert(args.snapshot, args.layer)
    else:
        path = args.output
        if os.path.lexists(path):
            raise FileExistsError(path)
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            part = Path(tmp) / "rows"
            with part.open("xb") as out:
                convert(args.snapshot, args.layer, out)
            os.link(part, path)


if __name__ == "__main__":
    main()
