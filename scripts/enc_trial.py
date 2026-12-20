"""Offline test of the two planners on NOAA US5SEAFK and US4OR1NE geometry.

Pass the two .000 paths with their updates alongside. This is NOT a sea trial.
"""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from occnet.bev.canoe import Scenario, TEST_POLAR
from occnet.bev.chart import Chart, unit
from occnet.bev.enc import convert
from occnet.bev.engine import Engine, Exposure
from occnet.bev.maneuver import KNOT
from occnet.bev.profile import Profile
from occnet.route.navigation import Local, Timeline


def run(chart, layer, point, heading):
    profile = Profile.load(Path("configs/vessel.yaml"))
    profile.vessel = replace(
        profile.vessel,
        gnss_frd_m=[0, 0, 0],
        maneuver=Scenario().limits,
        polar=TEST_POLAR,
    )
    rows = [
        dict(
            timestamp=t,
            lat=point.y,
            lon=point.x,
            heading_deg=heading,
            ref="True",
            pitch_deg=0,
            roll_deg=0,
        )
        for t in [9.8, 10.0, 10.2]
    ]
    rows.extend(
        [
            dict(
                type="cogsog",
                timestamp=9.8,
                cog_deg=heading,
                sog_kn=2 / KNOT,
                ref="True",
            ),
            dict(
                type="wind", ref="True(water)", timestamp=9.8, speed_kn=6, angle_deg=90
            ),
            dict(type="stw", timestamp=9.8, stw_kn=2 / KNOT),
            dict(type="rot", timestamp=9.8, rot_degmin=0),
            dict(type="current", timestamp=9.8, ref="True", drift_kn=0, set_deg=0),
        ]
    )
    sensors = Timeline(None, profile.settings("bow"), rows=rows)
    maps = np.zeros((360, 640, 4), np.uint8)
    maps[:, :, 0] = 255
    engine = Engine(
        profile,
        detector=SimpleNamespace(predict=lambda img: []),
        scene=SimpleNamespace(predict=lambda img: maps.copy()),
    )
    engine.surfaces["bow"] = SimpleNamespace(
        update=lambda *args, **kwargs: (
            np.zeros((360, 640), bool),
            [],
            dict(visibility="ok", objects=[]),
        )
    )
    dest = Local(point.y, point.x).latlon(unit(np.radians(heading)) * 300)
    state = engine.process(
        [Exposure("bow", 10, np.zeros((360, 640, 3), np.uint8))],
        sensors,
        10,
        chart=chart,
        destination=dest,
        propulsion=("power", "sail"),
    )
    if not any(z["inside"] and z["layer"] == layer for z in state["chart"]["nearby"]):
        raise RuntimeError(f"Missing GPS classification {layer}")
    power = state["cameras"]["bow"]["plan"]

    def result(p):
        return p.get("chart_reason") or p["method"]

    return dict(
        layer=layer,
        lat=point.y,
        lon=point.x,
        heading=heading,
        power=result(power),
        sail=result(power["sail"]),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cells", nargs="+", type=Path)
    args = parser.parse_args()
    chart = Chart(convert(args.cells))
    trials = []
    for layer, g, attrs in chart.rows:
        if layer not in ("TSSLPT", "TSEZNE", "FAIRWY"):
            continue
        point = g.representative_point()
        heading = attrs.get("ORIENT", 90)
        for off in (0, 180) if layer == "TSSLPT" else (0,):
            trial = run(chart, layer, point, (heading + off) % 360)
            trial.update(reverse=bool(off))
            trials.append(trial)
    print(
        json.dumps(
            dict(
                source=chart.source,
                simulated="GPS, dynamics, clear water mask, 300 m target",
                trials=trials,
            ),
            indent=2,
            ensure_ascii=False,
        )
    )
    if set(t["layer"] for t in trials) != {"TSSLPT", "TSEZNE", "FAIRWY"}:
        raise RuntimeError("Use the Seattle and Columbia River cells")
    for t in trials:
        if t["layer"] == "FAIRWY":
            continue
        allowed = (
            {"TSEZNE"}
            if t["layer"] == "TSEZNE"
            else {"tss_flow"}
            if t["reverse"]
            else {"direct", "replan", "sail"}
        )
        if not {t["power"], t["sail"]} <= allowed:
            raise RuntimeError(t)


if __name__ == "__main__":
    main()
