"""Install or update the user-scoped macOS Axiom recorder."""

import argparse
import os
import plistlib
import re
import subprocess
import sys
import zipfile
from pathlib import Path

LABEL = "local.occnet.axiom"
ROOT = Path.home() / "Library/Application Support/OCC-Net"
PLIST = Path.home() / "Library/LaunchAgents" / (LABEL + ".plist")
SOURCE = Path(__file__).resolve().parents[1] / "src/occnet/route"


def build(folder):
    # A small private copy avoids Desktop access prompts and project venv changes.
    temp = folder / "collector.tmp"
    with zipfile.ZipFile(temp, "w") as bundle:
        bundle.writestr(
            "__main__.py", "from occnet.route.collector import main\nmain()\n"
        )
        bundle.writestr("occnet/__init__.py", "")
        bundle.writestr("occnet/route/__init__.py", "")
        for filename in ("archive.py", "axiom.py", "gateway.py", "collector.py"):
            bundle.write(SOURCE / filename, "occnet/route/" + filename)
    target = folder / "collector.pyz"
    temp.replace(target)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--gateway-id", help="Six hexadecimal characters in the SeaTalk hello"
    )
    args = parser.parse_args()
    if sys.platform != "darwin":
        parser.error("This service requires macOS")
    gateway_id = args.gateway_id
    if PLIST.exists():
        old = plistlib.loads(PLIST.read_bytes())
        if old.get("Label") != LABEL:
            parser.error("Unexpected existing LaunchAgent")
        if not gateway_id:
            gateway_id = old["ProgramArguments"][-1]
    if not gateway_id or not re.fullmatch("[a-fA-F0-9]{6}", gateway_id):
        parser.error("Specify --gateway-id for the first installation")
    os.umask(0o077)
    ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    PLIST.parent.mkdir(parents=True, exist_ok=True)
    bundle = build(ROOT)
    service = {
        "Label": LABEL,
        "ProgramArguments": [
            str(Path(sys.executable).resolve()),
            "-I",
            "-S",
            str(bundle),
            "--gateway-id",
            gateway_id.lower(),
        ],
        "RunAtLoad": True,
        "KeepAlive": True,
        "ThrottleInterval": 20,
        "ProcessType": "Background",
        "StandardErrorPath": str(ROOT / "collector-error.log"),
    }
    temp = PLIST.with_suffix(".tmp")
    temp.write_bytes(plistlib.dumps(service))
    temp.replace(PLIST)
    domain = f"gui/{os.getuid()}"
    job = f"{domain}/{LABEL}"
    current = subprocess.run(
        ["launchctl", "print", job], capture_output=True, check=False
    )
    if current.returncode == 0:
        subprocess.run(["launchctl", "bootout", job], check=True)
        import time

        for _ in range(50):
            if subprocess.run(
                ["launchctl", "print", job], capture_output=True
            ).returncode:
                break
            time.sleep(0.2)
    subprocess.run(["launchctl", "bootstrap", domain, str(PLIST)], check=True)
    print("Installed", LABEL)


if __name__ == "__main__":
    main()
