"""Install independent macOS launch agents without depending on the Desktop session."""

import os
import plistlib
import shutil
import subprocess
import sys
from pathlib import Path

root = Path.home() / "Library/Application Support/OCC-Net/voyage"
src = Path(__file__).resolve().parent
os.umask(0o077)
root.mkdir(parents=True, exist_ok=True)
for name in sys.argv[1:]:
    if name == "bev-ui":
        # The running BEV handler reads assets per request. Keep the sensor
        # process, current observation and Osean pairing alive across UI updates.
        folder = root / "runtime/src/occnet/bev"
        source = src.parents[1] / "src/occnet/bev"
        for asset in ("ui.css", "ui.js", "index.html"):
            target = folder / asset
            content = (source / asset).read_bytes()
            if asset == "index.html":
                content = content.replace(
                    b'id="voyageControls"', b'id="voyageControls" data-voyage-lan', 1
                )
                if (
                    Path.home() / "Library/LaunchAgents/local.occnet.monitor.plist"
                ).is_file():
                    content = content.replace(
                        b'id="voyageMonitor"', b'id="voyageMonitor" data-installed', 1
                    )
                if (root / "replay-ui/serve.py").is_file():
                    content = content.replace(
                        b'id="voyageReplay"', b'id="voyageReplay" data-installed', 1
                    )
            staged = target.with_suffix(".stage")
            staged.write_bytes(content)
            staged.replace(target)
        print("Updated BEV web assets")
        continue
    assert name in (
        "video",
        "station",
        "dashboard",
        "lan",
        "monitor",
        "radar",
        "positions",
        "journal",
        "charts",
        "observations",
    )
    label = "local.occnet." + name
    program = root / ("lan.py" if name == "monitor" else name + ".py")
    shutil.copyfile(src / program.name, program)
    if name in ("observations", "lan", "monitor"):
        for dep in ("journal.py", "observations.py"):
            if not (root / dep).exists():
                shutil.copyfile(src / dep, root / dep)
    if name == "monitor":
        for filename in ("monitor.html", "preview.py", "chart.js"):
            shutil.copyfile(src / filename, root / filename)
        for filename in (
            "maplibre-gl.js",
            "maplibre-gl.css",
            "map-style.json",
            "viewer-code.txt",
        ):
            if not (root / filename).is_file():
                raise SystemExit("Missing voyage asset: " + filename)
    if name == "lan":
        import secrets

        for filename in ("monitor.html", "preview.py", "chart.js"):
            shutil.copyfile(src / filename, root / filename)
        assets = src.parents[2]
        for filename in ("maplibre-gl.js", "maplibre-gl.css"):
            shutil.copyfile(
                assets / "osean/flutter/assets/nav3d" / filename, root / filename
            )
        shutil.copyfile(
            assets / "Resonance/chartplotter/public/styles-base-local.json",
            root / "map-style.json",
        )
        if not (root / "viewer-code.txt").exists():
            (root / "viewer-code.txt").write_text(secrets.token_hex(8))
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
            *(["--local-only"] if name == "monitor" else []),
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
    if (
        subprocess.run(
            ["launchctl", "print", job], check=False, capture_output=True
        ).returncode
        == 0
    ):
        subprocess.run(["launchctl", "bootout", job], check=True)
        import time

        for _ in range(100):
            if subprocess.run(
                ["launchctl", "print", job], check=False, capture_output=True
            ).returncode:
                break
            time.sleep(0.2)
    subprocess.run(["launchctl", "bootstrap", domain, str(agent)], check=True)
    print("Installed", label)
