"""Passively journal the existing Quantum multicast feed, without radar control."""

import base64
import ipaddress
import json
import os
import shutil
import socket
import subprocess
import time
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
FOLDER = ROOT / "radar"


def channel():
    with urlopen("http://127.0.0.1:8001/api/sensors/raymarine", timeout=4) as response:
        devices = json.load(response)["devices"]
    dev = next(
        d for d in devices if d.get("kind") == "radar" and d.get("ageSec", 999) < 60
    )
    addr = dev["dataAddr"]
    src = dev["deviceAddr"]
    iface = subprocess.check_output(
        ["/usr/sbin/ipconfig", "getifaddr", "en0"], text=True
    ).strip()
    net = ipaddress.ip_network("198.18.0.0/15")
    if not ipaddress.ip_address(addr).is_multicast or not all(
        ipaddress.ip_address(ip) in net for ip in [iface, src]
    ):
        raise ValueError()
    return iface, addr, int(dev["dataPort"]), src


def status(state, **kwargs):
    tmp = ROOT / "radar.tmp"
    tmp.write_text(json.dumps(dict(time=time.time(), status=state, **kwargs)))
    tmp.replace(ROOT / "radar.json")


def collect():
    iface, addr, port, src = channel()
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 512 * 1024)
        sock.bind(("", port))
        sock.setsockopt(
            socket.IPPROTO_IP,
            socket.IP_ADD_MEMBERSHIP,
            socket.inet_aton(addr) + socket.inet_aton(iface),
        )
        sock.settimeout(8)
        n = last = 0
        while True:
            start = time.time()
            with (FOLDER / f"radar-{int(start * 1e6)}.jsonl").open(
                "x", buffering=1
            ) as f:
                while time.time() - start < 300:
                    data, (sender, sport) = sock.recvfrom(65535)
                    now = time.time()
                    if sender != src:
                        continue
                    f.write(
                        json.dumps(
                            {
                                "timestamp": now,
                                "sequence": n,
                                "src": src,
                                "port": sport,
                                "group": addr,
                                "dst_port": port,
                                "payload_b64": base64.b64encode(data).decode(),
                            },
                            separators=(",", ":"),
                        )
                        + "\n"
                    )
                    n += 1
                    if now - last >= 3:
                        os.fsync(f.fileno())
                        if shutil.disk_usage(ROOT).free < 5 * 1024**3:
                            raise OSError("low_space")
                        status("recording", packets=n)
                        last = now


if __name__ == "__main__":
    os.umask(0o077)
    FOLDER.mkdir(exist_ok=True)
    while True:
        try:
            collect()
        except Exception as exc:  # noqa: BLE001 - isolate stream failure, log type only
            status("waiting", reason=type(exc).__name__)
            time.sleep(5)
