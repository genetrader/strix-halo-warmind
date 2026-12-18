"""Compare file sizes with the measured deployment without loading weight data."""
from pathlib import Path
import argparse
import json
import stat


def compare(root, files):
    errors = []
    for name, expected in files.items():
        path = root / name
        try:
            info = path.stat()
        except OSError as e:
            errors.append(f"{name} ({e.strerror})")
            continue
        if not stat.S_ISREG(info.st_mode) or info.st_size != expected:
            errors.append(f"{name} expected {expected} bytes in a regular file, found {info.st_size}")
    return errors


if __name__ == "__main__":
    layout = json.loads(Path(__file__).with_name("layout.json").read_text())
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("role", choices=layout)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    files = layout[args.role]
    errors = compare(args.root, files)
    for error in errors:
        print(error)
    print(f"{len(files)-len(errors)} of {len(files)} reference file sizes matched for {args.role}")
    raise SystemExit(bool(errors))
