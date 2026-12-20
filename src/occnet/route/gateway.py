"""SeaTalk protocol 1. RAW ON is scoped to this TCP connection."""

import json

from .axiom import PGNS, Navigation

# Retain diagnostic evidence without collecting serial numbers or auth state.
FIELDS = {
    "hello": ("name", "proto", "fw", "via", "raw", "upSec", "reset"),
    "raw": ("on",),
    "canhealth": ("state", "rxFrames", "rxMissed", "netDrops", "upSec"),
    "product": ("src", "model", "modelVer"),
    "n2k_raw": ("pgn", "src", "dst", "prio", "hex"),
    "pgnseen": ("pgns",),
}


def navigation_row(row):
    kind = row.get("type")
    if not isinstance(kind, str) or kind not in FIELDS:
        return None
    if kind == "n2k_raw" and row.get("pgn") not in PGNS:
        return None
    if kind == "pgnseen":
        seen = row.get("pgns")
        if not isinstance(seen, list):
            return None
        return {"type": kind, "pgns": [pgn for pgn in PGNS if pgn in seen]}
    return dict(type=kind, **{k: row[k] for k in FIELDS[kind] if k in row})


def messages(stream, raw_socket=None, *, expected_id=None):
    """Require the firmware's initial greeting before writing to any port."""
    waiting = raw_socket is not None
    for line in stream:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if not isinstance(row, dict):
            continue
        if waiting:
            if row.get("type") == "busy":
                raise ConnectionError("SeaTalk 앱 연결 슬롯이 가득 찼습니다.")
            if (
                row.get("type") != "hello"
                or row.get("name") != "seatalk"
                or row.get("proto") != 1
                or row.get("via") == "bridge"
                or row.get("port") == 11051
                or type(row.get("raw")) is not bool
            ):
                raise ConnectionError("SeaTalk 앱 포트와 RAW 지원 펌웨어를 확인하세요.")
            if expected_id is not None and row.get("id") != expected_id:
                raise ConnectionError("등록된 선박의 게이트웨이 ID와 다릅니다.")
            raw_socket.sendall(b"RAW ON\n")
            waiting = False
        yield row


def inspect_log(stream):
    """Summarize complete messages by source, without exporting track coordinates."""
    from .navigation import timestamp

    nav = Navigation()
    sources = {}
    previous = {}
    last = None
    for line_no, line in enumerate(stream, 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise TypeError(f"Expected gateway object on line {line_no}")
        try:
            now = timestamp(row["timestamp"])
        except (TypeError, KeyError, ValueError, OverflowError) as exc:
            raise ValueError(f"Missing or invalid timestamp on line {line_no}") from exc
        if last is not None and now < last:
            raise ValueError(f"Non-chronological gateway log on line {line_no}")
        last = now
        event = navigation_row(row)
        if event is None:
            continue
        result = nav.ingest(dict(event, timestamp=now))
        if event["type"] in ("canhealth", "raw") and not nav.sources:
            previous.clear()
        if result is None:
            continue
        src, pgn = row["src"], row["pgn"]
        source = sources.setdefault(
            src,
            {"messages": {}, "switches": 0, "stops": 0, "pages": 0, "max_gap_s": None},
        )
        if src in nav.products:
            source["product"] = nav.products[src]
        counts = source["messages"]
        counts[pgn] = counts.get(pgn, 0) + 1
        if pgn == 129284:
            key = result["waypoint_id"], result["latlon"]
            if src in previous:
                when, old = previous[src]
                source["switches"] += int(old != key)
                source["max_gap_s"] = round(
                    max(source["max_gap_s"] or 0, now - when), 3
                )
            previous[src] = now, key
        elif pgn == 129285:
            source["pages"] += 1
            source["last_page_size"] = len(result["waypoints"])
        elif result["terminated"] and src in previous:
            source["stops"] += 1
            del previous[src]
    if last is None:
        raise ValueError("Empty gateway log")
    nav.expire(last)
    return {
        "gateway": nav.gateway,
        "raw": nav.raw,
        "sources": sources,
        "errors": nav.errors,
        "incomplete": len(nav.pending),
    }
