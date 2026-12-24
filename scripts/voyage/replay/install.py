"""Install the independent macOS replay service against a prepared local dataset."""

import os
import plistlib
import shutil
import subprocess
import sys
import time
from pathlib import Path

os.umask(0o077)
src = Path(__file__).resolve().parent
dataset = Path(sys.argv[1]).resolve(strict=True)
assert (dataset / "session.json").is_file()
folder = dataset.parent / "replay-ui"
folder.mkdir(exist_ok=True)
model = dataset.parent / "replay-vision"
python = model / ".venv/bin/python"
if not python.is_file():
    python = Path(sys.executable).resolve()
for name in [
    "index.html",
    "style.css",
    "serve.py",
    "app.js",
    "overlay.js",
    "fusion.js",
    "avoidance.js",
    "vision.py",
]:
    tmp = folder / (name + ".part")
    shutil.copyfile(src / name, tmp)
    tmp.replace(folder / name)
label = "local.occnet.replay"
domain = f"gui/{os.getuid()}"
agent = Path.home() / "Library/LaunchAgents" / (label + ".plist")
agent.write_bytes(
    plistlib.dumps(
        {
            "Label": label,
            "ProgramArguments": [
                str(python),
                "-I",
                "-u",
                str(folder / "serve.py"),
                str(dataset),
            ],
            "EnvironmentVariables": {
                "YOLO_CONFIG_DIR": str(model),
                "MPLCONFIGDIR": str(model),
            },
            "WorkingDirectory": str(folder),
            "RunAtLoad": True,
            "KeepAlive": True,
            "ThrottleInterval": 8,
            "StandardErrorPath": str(folder / "replay.log"),
        }
    )
)
job = domain + "/" + label
if (
    subprocess.run(
        ["launchctl", "print", job], capture_output=True, check=False
    ).returncode
    == 0
):
    subprocess.run(["launchctl", "bootout", job], check=True)
    for _ in range(60):
        if subprocess.run(
            ["launchctl", "print", job], capture_output=True, check=False
        ).returncode:
            break
        time.sleep(0.2)
subprocess.run(["launchctl", "bootstrap", domain, str(agent)], check=True)
