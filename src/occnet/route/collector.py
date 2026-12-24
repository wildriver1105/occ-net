"""Unattended SeaTalk navigation capture. Standard library only for launchd."""

import argparse
import json
import os
import shutil
import socket
import time
from datetime import UTC, datetime
from ipaddress import IPv4Address
from pathlib import Path

from .archive import Archive
from .axiom import Navigation
from .gateway import messages, navigation_row

ROOT = Path.home() / "Library/Application Support/OCC-Net/axiom"
HOST = "seatalk.local"
PORT = 11050
TIMEOUT = 12
MAX_DELAY = 30


def connect():
    # Resolve again on every attempt. DHCP addresses change across power cycles.
    try:
        ip = IPv4Address(socket.gethostbyname(HOST))
    except socket.gaierror as exc:
        raise ConnectionError("seatalk.local 주소 검색 중") from exc
    if (
        not ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_reserved
        or ip.is_unspecified
    ):
        raise ConnectionError("게이트웨이의 로컬 IPv4 주소를 확인하세요.")
    return socket.create_connection((str(ip), PORT), timeout=5)


def publish(root, status, **fields):
    temp = root / "status.tmp"
    temp.write_text(
        json.dumps(
            {"status": status, "updated": time.time(), **fields},
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    temp.replace(root / "status.json")


def status(root=ROOT):
    try:
        data = json.loads((root / "status.json").read_text(encoding="utf-8"))
        age = time.time() - data["updated"]
        if not 0 <= age <= data.get("retry_s", 0) + TIMEOUT + 8:
            return {"status": "stale"}
        return data
    except FileNotFoundError:
        return None
    except (ValueError, OSError, TypeError, KeyError):
        return {"status": "unavailable"}


def lines(sock):
    """Bound a line and its delivery time even if a peer only trickles bytes."""
    buf = bytearray()
    deadline = time.monotonic() + TIMEOUT
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("게이트웨이 응답 시간 초과")
        sock.settimeout(remaining)
        chunk = sock.recv(16384)
        if not chunk:
            raise ConnectionError("게이트웨이 연결 끊김")
        buf.extend(chunk)
        while (end := buf.find(b"\n")) >= 0:
            if end > 8192:
                raise ConnectionError("게이트웨이 메시지 길이 초과")
            yield bytes(buf[:end])
            del buf[: end + 1]
            deadline = time.monotonic() + TIMEOUT
        if len(buf) > 8192:
            raise ConnectionError("게이트웨이 메시지 길이 초과")


def write_row(file, row):
    file.write(
        json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        + "\n"
    )


def check_space(root):
    if shutil.disk_usage(root).free < 1024**3:
        raise OSError("저장 공간이 1 GiB 미만입니다.")


def capture(sock, root, expected_id, *, mirror=False):
    # A new decoder per socket prevents stale legs and fragments crossing sessions.
    nav = Navigation()
    rows = messages(lines(sock), sock, expected_id=expected_id)
    first = next(rows)
    start = time.monotonic()
    wall = time.time()
    session = root / datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
    session.mkdir(mode=0o700)
    counts = {}
    next_status = start
    next_space = start + 60
    with (
        Archive(session, navigation_row(first), mirror) as archive,
        (session / "gateway.jsonl").open("x", encoding="utf-8", buffering=1) as raw,
        (session / "navigation.jsonl").open(
            "x", encoding="utf-8", buffering=1
        ) as decoded,
    ):
        hello = navigation_row(first)
        write_row(raw, dict(hello, timestamp=wall))
        for row in rows:
            now = time.monotonic()
            if nav.raw is None and now - start > TIMEOUT:
                raise TimeoutError("RAW ON 응답 시간 초과")
            # A sleeping Mac can pause its monotonic clock. Do not timestamp
            # new data or assemble partial frames across that discontinuity.
            if abs(time.time() - wall - (now - start)) > 5:
                raise ConnectionError("시계 변경 감지, 수신 시각 재설정")
            if now >= next_space:
                check_space(root)
                next_space = now + 60
            archive.record(row, wall + (now - start))
            event = navigation_row(row)
            if event is not None:
                event["timestamp"] = wall + (now - start)
                write_row(raw, event)
                result = nav.ingest(event)
                if nav.raw is False:
                    raise ConnectionError("게이트웨이에서 RAW 수신이 꺼졌습니다.")
                if result is not None:
                    pgn = event["pgn"]
                    counts[pgn] = counts.get(pgn, 0) + 1
                    write_row(
                        decoded,
                        {
                            "timestamp": event["timestamp"],
                            "src": event["src"],
                            "pgn": pgn,
                            **result,
                        },
                    )
            if now >= next_status and nav.raw:
                nav.expire(wall + (now - start))
                publish(
                    root,
                    "recording",
                    session=session.name,
                    counts=counts,
                    archive=archive.snapshot(),
                    errors=nav.errors,
                    sources=sorted(nav.sources),
                )
                next_status = now + 3


def run(root, expected_id, *, wait=time.sleep, mirror=False):
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    delay = 2
    while True:
        publish(root, "connecting")
        started = None
        try:
            check_space(root)
            with connect() as sock:
                started = time.monotonic()
                capture(sock, root, expected_id, mirror=mirror)
        except (OSError, ValueError, RecursionError) as exc:
            if started is not None and time.monotonic() - started >= 30:
                delay = 2
            publish(root, "waiting", retry_s=delay, reason=str(exc))
            wait(delay)
            delay = min(2 * delay, MAX_DELAY)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gateway-id", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    run(ROOT, args.gateway_id, mirror=True)


if __name__ == "__main__":
    main()
