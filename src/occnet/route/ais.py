"""Reassembled AIS700 position reports from the SeaTalk gateway."""

from dataclasses import dataclass
import math
import struct

TTL = 45.0


@dataclass(frozen=True)
class Report:
    time: float
    mmsi: str
    lat: float
    lon: float
    cog: float | None
    sog: float | None  # m/s
    accurate: bool


def decode(row, t):
    """The Class A/B PGNs share the same little-endian position prefix."""
    data = row.get("hex")
    if not isinstance(data, str) or len(data) not in (52, 54, 56):
        return None
    try:
        raw = bytes.fromhex(data)
    except ValueError:
        return None
    if len(raw) * 2 != len(data) or row.get("len") != len(raw):
        return None
    msg = raw[0] & 63
    if not (
        (row.get("pgn") == 129038 and msg in (1, 2, 3) and len(raw) in (27, 28))
        or (row.get("pgn") == 129039 and msg == 18 and len(raw) in (26, 27))
    ):
        return None
    # Transceiver codes 2/3 are transmissions, 4 is own information.
    if raw[20] >> 3 not in (0, 1, 31):
        return None
    ident, lon, lat, flags, cog, sog = struct.unpack_from("<IiiBHH", raw, 1)
    if not (
        2000000 <= ident <= 999999999
        and abs(lon) <= 1800000000
        and abs(lat) < 900000000
    ):
        return None
    return Report(
        t,
        f"{ident:09d}",
        lat / 1e7,
        lon / 1e7,
        math.degrees(cog / 10000) % 360 if cog <= 62832 else None,
        sog / 100 if sog <= 5260 else None,
        bool(flags & 1),
    )
