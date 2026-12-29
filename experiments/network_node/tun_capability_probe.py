#!/usr/bin/env python3
"""Verify a Linux TUN interface can be attached and used by a MatrixFlow agent."""
import argparse
import fcntl
import json
import os
import platform
import stat
import struct
import subprocess


TUNSETIFF = 0x400454CA
IFF_TUN = 0x0001
IFF_NO_PI = 0x1000


def run_json(*command):
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    return json.loads(result.stdout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="mftun0")
    parser.add_argument("--expected-address", required=True)
    parser.add_argument("--expected-mtu", type=int, default=1400)
    args = parser.parse_args()

    if platform.system() != "Linux":
        raise SystemExit("TUN overlay pilot requires Linux")
    device = "/dev/net/tun"
    if not os.path.exists(device) or not stat.S_ISCHR(os.stat(device).st_mode):
        raise SystemExit("/dev/net/tun is unavailable or is not a character device")

    links = run_json("ip", "-j", "link", "show", "dev", args.device)
    addresses = run_json("ip", "-j", "-4", "addr", "show", "dev", args.device)
    if not links or not addresses:
        raise SystemExit("TUN link or IPv4 address is missing")
    link = links[0]
    info = addresses[0]
    actual_addresses = [
        f'{item["local"]}/{item["prefixlen"]}'
        for item in info.get("addr_info", []) if item.get("family") == "inet"
    ]
    if args.expected_address not in actual_addresses:
        raise SystemExit(f"expected {args.expected_address}, got {actual_addresses}")
    if link.get("mtu") != args.expected_mtu:
        raise SystemExit(f"expected MTU {args.expected_mtu}, got {link.get('mtu')}")
    if "UP" not in link.get("flags", []):
        raise SystemExit("TUN interface is not UP")

    fd = os.open(device, os.O_RDWR | os.O_NONBLOCK)
    try:
        request = struct.pack("16sH", args.device.encode("ascii"), IFF_TUN | IFF_NO_PI)
        response = fcntl.ioctl(fd, TUNSETIFF, request)
        attached = response[:16].split(b"\0", 1)[0].decode("ascii")
        if attached != args.device:
            raise SystemExit(f"attached to unexpected interface: {attached}")
    finally:
        os.close(fd)

    route = subprocess.run(
        ["ip", "-4", "route", "get", "10.239.0.1"],
        check=True, capture_output=True, text=True
    ).stdout.strip()
    if f"dev {args.device}" not in route:
        raise SystemExit(f"overlay route not using TUN device: {route}")

    print(json.dumps({
        "result": "TUN_CAPABLE",
        "hostname": platform.node(),
        "machine": platform.machine(),
        "device": args.device,
        "address": args.expected_address,
        "mtu": args.expected_mtu,
        "route_to_overlay_gateway": route,
        "device_attach": "PASS",
    }, sort_keys=True))


if __name__ == "__main__":
    main()
