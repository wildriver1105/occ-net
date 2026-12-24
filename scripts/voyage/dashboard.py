"""Supervise the local dashboard without tying storage to the chart UI."""

import ipaddress
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
RUNTIME = ROOT / "runtime"
BACKEND = "http://127.0.0.1:8787"
LINK = Path("/Users/Shared/boat_maintenance/data/osean.json")


def address():
    for interface in ("en1", "en0"):
        r = subprocess.run(
            ["/usr/sbin/ipconfig", "getifaddr", interface],
            check=False,
            capture_output=True,
            text=True,
        )
        if r.returncode:
            continue
        ip = ipaddress.ip_address(r.stdout.strip())
        if any(
            ip in ipaddress.ip_network(n)
            for n in ("192.168.0.0/16", "10.0.0.0/8", "172.16.0.0/12")
        ):
            return str(ip)


def invoke(ip):
    args = [
        sys.executable,
        "-I",
        "-S",
        "-u",
        "-c",
        "import sys;sys.path[:0]=['src','packages'];from occnet.cli import app;app()",
        "bev",
        "--host",
        "127.0.0.1",
        "--gateway-port",
        "18788",
        "--axiom",
        "--config",
        "configs/vessel.yaml",
        "--out",
        str(ROOT / "bev"),
    ]
    if ip and LINK.is_file():
        try:
            link = json.loads(LINK.read_text())
            if link.get("status") == "active" and link.get("access") != "off":
                args.extend(["--osean-link", str(LINK), "--osean-lan", ip])
        except (OSError, ValueError):
            pass
    return subprocess.Popen(args, cwd=RUNTIME)


def main():
    os.umask(0o077)
    ip = address()
    proc = invoke(ip)

    def stop(*_):
        raise SystemExit

    signal.signal(signal.SIGTERM, stop)
    failures = 0
    try:
        while proc.poll() is None:
            time.sleep(5)
            current = address()
            if current and current != ip:
                break
            try:
                with urlopen(BACKEND + "/state", timeout=3) as r:
                    state = json.load(r)
                if state.get("mode") == "sensor" and state.get("status") in (
                    "error",
                    "stale",
                ):
                    # A closed gateway session cannot share a partial decoder with the next one.
                    break
                failures = 0
            except (ValueError, OSError):
                failures += 1
                if failures >= 6:
                    break
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(10)
            except subprocess.TimeoutExpired:
                proc.terminate()


if __name__ == "__main__":
    main()
