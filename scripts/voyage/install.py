"""Install independent macOS launch agents without depending on the Desktop session."""

import os, sys, shutil, plistlib, subprocess
from pathlib import Path

root = Path.home() / "Library/Application Support/OCC-Net/voyage"
src = Path(__file__).resolve().parent
os.umask(0o077)
root.mkdir(parents=True, exist_ok=True)
for name in sys.argv[1:]:
    assert name in ("video", "station", "dashboard", "lan", "radar")
    label = "local.occnet." + name
    program = root / (name + ".py")
    shutil.copyfile(src / program.name, program)
    if name == "lan":
        shutil.copyfile(src / "monitor.html", root / "monitor.html")
    if name == "video":
        shutil.copyfile(src / "onvif.py", root / "onvif.py")
    if name == "video" and not (root / "network-video-paused").exists():
        (root / "record-network-video").touch()
    agent = Path.home() / "Library/LaunchAgents" / (label + ".plist")
    service = {
        "Label": label,
        "ProgramArguments": [
            str(Path(sys.executable).resolve()),
            "-I",
            "-u",
            str(program),
        ],
        "WorkingDirectory": str(root),
        "RunAtLoad": True,
        "KeepAlive": True,
        "ThrottleInterval": 5,
        "ExitTimeOut": 20,
        "StandardErrorPath": str(root / (name + ".log")),
        "StandardOutPath": str(root / (name + ".log")),
        "EnvironmentVariables": {
            "PATH": "/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin"
        },
    }
    agent.write_bytes(plistlib.dumps(service))
    domain = f"gui/{os.getuid()}"
    job = domain + "/" + label
    if subprocess.run(["launchctl", "print", job], capture_output=True).returncode == 0:
        subprocess.run(["launchctl", "bootout", job], check=True)
        import time

        for _ in range(100):
            if subprocess.run(
                ["launchctl", "print", job], capture_output=True
            ).returncode:
                break
            time.sleep(0.2)
    subprocess.run(["launchctl", "bootstrap", domain, str(agent)], check=True)
    print("Installed", label)
