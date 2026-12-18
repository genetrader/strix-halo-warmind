"""Read Linux USB4 link state, route selection and interface byte counters."""
import argparse
import ipaddress
import json
from pathlib import Path
import subprocess
import time


def counters(net):
    return [int((net / "statistics" / (d + "_bytes")).read_text()) for d in ("rx", "tx")]


def inspect(net, peer):
    device = (net / "device").resolve(strict=True)
    router = next((p for p in (device, device.parent)
                   if (p / "rx_speed").is_file() and (p / "tx_speed").is_file()), None)
    if router is None or not (router / "subsystem").resolve().name == "thunderbolt":
        raise ValueError("USB4 router speed attributes unavailable")
    result = {"interface": net.name, "carrier": int((net / "carrier").read_text())}
    for d in ("rx", "tx"):
        rate = (router / (d + "_speed")).read_text().split()
        if rate[1:] != ["Gb/s"]:
            raise ValueError("unknown lane speed units")
        lanes = int((router / (d + "_lanes")).read_text())
        result[d] = dict(lanes=lanes, lane_gbps=float(rate[0]), raw_gbps=lanes * float(rate[0]))
    if peer:
        route = json.loads(subprocess.check_output(["ip", "-j", "-4", "route", "get", str(peer)]))[0]
        result["unbound_route"] = route.get("dev")
        result["unbound_matches"] = route.get("dev") == net.name
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("interface", choices=sorted(p.name for p in Path("/sys/class/net").iterdir()))
    parser.add_argument("--peer", type=ipaddress.IPv4Address)
    parser.add_argument("--seconds", type=int, choices=range(1, 61), metavar="1..60", default=2)
    args = parser.parse_args()
    net = Path("/sys/class/net") / args.interface
    result = inspect(net, args.peer)
    before = counters(net)
    start = time.monotonic()
    time.sleep(args.seconds)
    after = counters(net)
    elapsed = time.monotonic() - start
    if inspect(net, args.peer) != result or any(b < a for a, b in zip(before, after)):
        raise RuntimeError("link, route or counters changed during sampling")
    for d, a, b in zip(("rx", "tx"), before, after):
        result[d]["observed_gbps"] = round((b - a) * 8e-9 / elapsed, 6)
    print(json.dumps(result))
    return 0 if result["carrier"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
