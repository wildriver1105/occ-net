"""Independent, rotating gateway journal with a read-only localhost mirror."""

import json
import os
import socket
import time

PORT = 18788
INTERVAL = 300
PRIVATE = {"id", "serial", "token", "auth", "authed", "password", "key", "authRequired"}


class Archive:
    def __init__(self, folder, greeting, mirror=False):
        self.folder = folder
        self.greeting = dict(greeting, raw=False)
        self.server = self.peer = self.file = None
        self.written = self.rejected = 0
        self.health = {}
        self.last_data = None
        self.channels = {}
        self.raw = False
        self.mirror = mirror
        self.next_bind = self.next_sync = self.next_part = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        for resource in (self.peer, self.server, self.file):
            if resource is not None:
                resource.close()

    def relay(self, line, now):
        # Only mirror already-received messages. Never forward commands upstream.
        if self.server is None and now >= self.next_bind:
            self.next_bind = now + 10
            try:
                self.server = socket.create_server(("127.0.0.1", PORT), backlog=1)
                self.server.setblocking(False)
            except OSError:
                return
        if self.server is None:
            return
        try:
            conn, _ = self.server.accept()
        except OSError:
            conn = None
        if conn:
            if self.peer:
                self.peer.close()
            self.peer = conn
            conn.setblocking(False)
            line = (
                json.dumps(self.greeting).encode()
                + b'\n{"type":"raw","on":true}\n'
                + line
            )
        if self.peer:
            try:
                try:
                    if not self.peer.recv(1024):
                        raise ConnectionError()
                except BlockingIOError:
                    pass
                self.peer.sendall(line)
            except OSError:
                self.peer.close()
                self.peer = None

    def record(self, row, timestamp):
        kind = row.get("type")
        if not isinstance(kind, str) or kind in ("hello", "auth", "credentials"):
            return
        if kind == "raw":
            self.raw = row.get("on") is True
        if kind == "canhealth":
            self.health = {
                k: row[k]
                for k in (
                    "rxFrames",
                    "rxMissed",
                    "netDrops",
                    "upSec",
                    "state",
                    "rxErr",
                    "txErr",
                )
                if k in row
            }
            self.health["timestamp"] = timestamp
        now = time.monotonic()
        if now >= self.next_part or not self.file:
            if self.file:
                self.file.close()
            self.file = (self.folder / f"seatalk-{int(timestamp * 1e6)}.jsonl").open(
                "xb", buffering=0
            )
            self.next_part = now + INTERVAL
        data = {k: v for k, v in row.items() if k not in PRIVATE}
        data.update(timestamp=timestamp, sequence=self.written)
        try:
            line = (
                json.dumps(data, allow_nan=False, separators=(",", ":")).encode()
                + b"\n"
            )
        except (ValueError, TypeError):
            self.rejected += 1
            return
        if self.file.write(line) != len(line):
            raise OSError("short journal write")
        if kind in (
            "position",
            "gnss",
            "heading",
            "attitude",
            "cogsog",
            "wind",
            "depth",
            "ais_raw",
            "stw",
            "variation",
            "rudder",
            "rot",
            "current",
        ):
            self.last_data = timestamp
            self.channels[kind] = timestamp
        self.written += 1
        if now >= self.next_sync:
            os.fsync(self.file.fileno())
            self.next_sync = now + 2
        if self.mirror and self.raw:
            self.relay(line, now)

    def snapshot(self):
        return dict(
            rows=self.written,
            rejected=self.rejected,
            health=self.health,
            channels=self.channels,
            last_data=self.last_data,
            mirror=self.server is not None,
            attached=self.peer is not None,
        )
