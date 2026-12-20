"""Reconstruct the 1214 sparse runtime view. Never load this as a standalone model."""
import argparse
import ctypes as c
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile

if __package__:
    from . import prepare_engram as engram
else:
    import prepare_engram as engram

HERE = Path(__file__).resolve().parent
HEADER = 5832704
SIZE = 365713686528
HEAD_HASH = "65ad39b92ba07597b4b97e8206b56be93b9cea26edd6bf7592d4ca972222ac81"


def header(source, layout):
    with source.open("rb") as f:
        data = f.read(HEADER)
    if hashlib.sha256(data).hexdigest() != layout["source"]:
        raise ValueError("Unexpected GGUF prefix")
    for old, new in (
        (b"DeepSeek V4.1 Flash 1017", b"WARMIND 1214 Strix"),
        (b"https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017",
         b"https://huggingface.co/jcartu/WARMIND-1214"),
        (b"1bae0e1088993b9b82de08f59de5be5a34e42170", b"d0b47064f3c10fd4d4a8f02badc9427bf9e3c9d0"),
    ):
        data = data.replace(old, new.ljust(len(old)))
    if hashlib.sha256(data).hexdigest() != layout["target"]:
        raise ValueError("Header mismatch")
    return data


def read(f, start, size):
    f.seek(start)
    data = f.read(size)
    if len(data) != size:
        raise EOFError("Incomplete tensor")
    return data


def write_checked(out, offset, blocks, expected):
    digest = hashlib.sha256()
    if out is not None:
        out.seek(offset)
    for block in blocks:
        digest.update(block)
        if out is not None:
            out.write(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"Checksum mismatch at {offset}")


def project(lib, f, meta, base, key, dims, kind):
    entry = meta[key]
    width = dims[0]
    rows = math.prod(dims[1:])
    dt = {"F32": 4, "BF16": 2, "F8_E4M3": 1}[entry["dtype"]]
    if entry["shape"] != dims[::-1] or kind not in (0, 1):
        raise ValueError(key)
    start, end = entry["data_offsets"]
    if end - start != rows * width * dt:
        raise ValueError(key)
    if dt == 1:
        scale = meta[key[:-6] + "scale"]
        if (rows % 32 or width % 32 or scale["shape"] != [rows // 32, width // 32]
                or scale["dtype"] != "F8_E8M0"):
            raise ValueError(key)
    for i in range(0, rows, 1024):
        n = min(1024, rows - i)
        data = read(f, base + start + i * width * dt, n * width * dt)
        scales = None
        if dt == 1:
            scales = read(f, base + scale["data_offsets"][0] + i * width // 1024, n * width // 1024)
        buf = c.create_string_buffer(n * width * (2 if kind else 4))
        if lib.cast1214(buf, data, scales, n, width, dt, kind):
            raise ValueError(f"Cast error in {key}")
        yield buf.raw


def head_blocks(lib, path):
    if path.stat().st_size != 129280 * 10240:
        raise ValueError("Expected 1214 head.bf16")
    with path.open("rb") as f:
        while data := f.read(256 * 10240):
            buf = c.create_string_buffer(len(data) // 64 * 34)
            if lib.q8(buf, data, len(data) // 64):
                raise ValueError("Invalid output head")
            yield buf.raw


def build(args, tmp, out):
    layout = json.loads((HERE / "view-layout.json").read_bytes())
    prefix = header(args.prefix, layout)
    if out is not None:
        out.write(prefix)
        out.truncate(SIZE)
    so = tmp / "cast.so"
    subprocess.run([os.environ.get("CC", "cc"), "-O3", "-ffp-contract=off", "-shared", "-fPIC",
                    str(HERE / "view_cast.c"), "-o", str(so)], check=True)
    lib = c.CDLL(str(so.resolve()))
    lib.cast1214.argtypes = [c.c_void_p, c.c_char_p, c.c_char_p, c.c_uint, c.c_uint, c.c_int, c.c_int]
    lib.q8.argtypes = [c.c_void_p, c.c_char_p, c.c_uint]
    index = json.loads((args.snapshot / "model.safetensors.index.json").read_bytes())["weight_map"]
    groups = {}
    for key, dims, kind, offset, digest in layout["tensors"].values():
        shard = index[key]
        if Path(shard).name != shard or not shard.endswith(".safetensors"):
            raise ValueError(shard)
        groups.setdefault(shard, []).append((key, dims, kind, offset, digest))
    for shard in sorted(groups):
        with (args.snapshot / shard).open("rb") as f:
            size = int.from_bytes(f.read(8), "little")
            if not 0 < size <= 100_000_000:
                raise ValueError(shard)
            meta = json.loads(f.read(size))
            base = f.tell()
            for key, dims, kind, offset, digest in groups[shard]:
                write_checked(out, offset, project(lib, f, meta, base, key, dims, kind), digest)
    print(len(layout["tensors"]), "auxiliary tensors matched", flush=True)
    write_checked(out, layout["head"][2], head_blocks(lib, args.head), HEAD_HASH)
    print("Compatibility head matched", flush=True)
    if out is not None:
        for layer, (_, _, offset, _) in engram.TABLES.items():
            out.seek(offset)
            engram.convert(args.snapshot, layer, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("prefix", type=Path)
    parser.add_argument("head", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verify-aux", action="store_true", help="Check prefix, 603 tensors and head only")
    mode.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output and os.path.lexists(args.output):
        raise FileExistsError(args.output)
    with tempfile.TemporaryDirectory(dir=args.output.parent if args.output else None) as d:
        tmp = Path(d)
        if args.verify_aux:
            build(args, tmp, None)
        else:
            part = tmp / "view"
            with part.open("xb") as out:
                build(args, tmp, out)
            os.link(part, args.output)


if __name__ == "__main__":
    main()
