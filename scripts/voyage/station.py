"""Independent bridge journal of the existing Resonance feed."""

import json
import os
import shutil
import signal
import threading
import time
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
DONE = threading.Event()


def write(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False))
    temp.replace(path)


def bridge():
    # A second path from an existing connection, with no extra gateway clients.
    folder = ROOT / "bridge"
    folder.mkdir(exist_ok=True)
    while not DONE.is_set():
        try:
            with urlopen("http://127.0.0.1:8002/ap/stream", timeout=12) as response:
                while not DONE.is_set():
                    if shutil.disk_usage(ROOT).free < 3 * 1024**3:
                        raise OSError("low_space")
                    start = time.time()
                    n = last = 0
                    path = folder / f"bridge-{int(start * 1e6)}.jsonl"
                    with path.open("x", buffering=1) as out:
                        while not DONE.is_set() and time.time() - start < 300:
                            line = response.readline(32768)
                            if not line:
                                raise EOFError()
                            if not line.startswith(b"data:"):
                                continue
                            try:
                                row = json.loads(line[5:])
                            except ValueError:
                                continue
                            if not isinstance(row, dict) or row.get("type") in (
                                "hello",
                                "auth",
                                "credentials",
                            ):
                                continue
                            now = time.time()
                            for field in (
                                "token",
                                "key",
                                "serial",
                                "id",
                                "password",
                                "auth",
                                "authed",
                                "authRequired",
                            ):
                                row.pop(field, None)
                            row.update(timestamp=now, sequence=n)
                            out.write(
                                json.dumps(row, separators=(",", ":"), allow_nan=False)
                                + "\n"
                            )
                            n += 1
                            if now - last >= 3:
                                os.fsync(out.fileno())
                                write(
                                    ROOT / "bridge.json",
                                    {"time": now, "rows": n, "status": "recording"},
                                )
                                last = now
        except Exception as exc:  # noqa: BLE001 - isolate stream failure, log type only
            write(
                ROOT / "bridge.json",
                {"time": time.time(), "status": "waiting", "error": type(exc).__name__},
            )
            DONE.wait(4)


if __name__ == "__main__":
    os.umask(0o077)
    signal.signal(signal.SIGTERM, lambda *_: DONE.set())
    bridge()
