"""Loopback-only integration check. Temporary servers and synthetic observations."""

import json
from pathlib import Path
import socketserver
import struct
import math
from tempfile import TemporaryDirectory
import threading
import time
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from contextlib import ExitStack
from websockets.sync.server import serve
from websockets.exceptions import ConnectionClosed
from occnet.bev.server import Dashboard, handler
from occnet.bev.profile import Profile
from occnet.bev.signalk import BASE
from occnet.bev.radar_pb2 import RadarMessage

LOCAL = "127.0.0.1"


def radar(ws):
    assert ws.request.path == BASE + "/test/spokes"
    try:
        while True:
            now = round(time.time() * 1000)
            packet = RadarMessage()
            for angle, code, distance in ((0, 15, 30), (256, 18, 19), (1792, 19, 22)):
                arr = bytearray(101)
                arr[distance : distance + 2] = bytes([code, code])
                arr[33] = 20
                packet.spokes.add(angle=angle, range=100, data=bytes(arr), time=now)
            ws.send(packet.SerializeToString())
            time.sleep(0.1)
    except ConnectionClosed:
        pass


class Navigation(socketserver.StreamRequestHandler):
    def handle(self):
        # Heading 45°, contact 45° to starboard = east at 20 m.
        ais = bytearray(28)
        struct.pack_into(
            "<BIiiBHH",
            ais,
            0,
            1,
            211111111,
            1290002191,
            350000000,
            1,
            round(1.5 * math.pi * 1e4),
            100,
        )
        rows = [
            dict(type="ais_raw", pgn=129038, src=1, len=len(ais), hex=ais.hex()),
            dict(type="cogsog", sog_kn=1.94384, cog_deg=90, ref="True"),
            dict(type="position", lat=35, lon=129),
            dict(type="heading", heading_deg=45, ref="True"),
            dict(type="attitude", pitch_deg=0, roll_deg=0),
        ]
        try:
            while True:
                for row in rows:
                    self.wfile.write(json.dumps(row).encode() + b"\n")
                time.sleep(0.05)
        except OSError:
            pass


def main():
    with ExitStack() as stack:

        def start(s):
            stack.enter_context(s)
            threading.Thread(target=s.serve_forever, daemon=True).start()
            stack.callback(s.shutdown)
            return s

        stream = start(serve(radar, LOCAL, 0))
        stream_port = stream.socket.getsockname()[1]

        class Discovery(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == BASE:
                    data = dict(
                        test=dict(
                            name="Signal K test",
                            spokeDataUrl=f"ws://{LOCAL}:{stream_port}{BASE}/test/spokes",
                        )
                    )
                elif self.path == BASE + "/test/capabilities":
                    data = dict(
                        spokesPerRevolution=2048,
                        maxSpokeLength=1024,
                        legend=dict(
                            pixelColors=16,
                            strongReturn=13,
                            dopplerApproaching=18,
                            dopplerReceding=19,
                            historyStart=20,
                        ),
                    )
                else:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps(data).encode())

        discovery = start(ThreadingHTTPServer((LOCAL, 0), Discovery))
        nav = start(socketserver.ThreadingTCPServer((LOCAL, 0), Navigation))
        folder = Path(stack.enter_context(TemporaryDirectory()))
        profile = Profile.load(Path("configs/vessel.yaml"))
        profile.vessel.gnss_frd_m = [0, 0, 0]
        app = Dashboard(profile, folder)
        stack.callback(app.radar.close)
        stack.callback(app.close)
        web = start(ThreadingHTTPServer((LOCAL, 0), handler(app)))

        def api(path, body=None):
            http = HTTPConnection(LOCAL, web.server_port, timeout=5)
            try:
                http.request(
                    "POST" if body else "GET",
                    path,
                    json.dumps(body) if body else None,
                    {
                        "Content-Type": "application/json",
                        "Origin": f"http://{LOCAL}:{web.server_port}",
                    },
                )
                res = http.getresponse()
                item = json.loads(res.read())
                assert res.status == 200, item
                return item
            finally:
                http.close()

        def wait_for(check):
            for _ in range(100):
                state = api("/state")
                if check(state):
                    return state
                time.sleep(0.1)
            raise RuntimeError(
                [state.get("status"), state.get("message"), state.get("radar")]
            )

        endpoint = dict(host=LOCAL, port=discovery.server_port)
        assert "radar" not in api("/state")
        assert (
            api("/radar", dict(action="discover", **endpoint))["devices"][0]["id"]
            == "test"
        )
        api("/radar", dict(action="connect", key="test", mount={}, **endpoint))
        unaligned = wait_for(
            lambda s: s.get("radar", {}).get("layer", {}).get("echoes") == 6
        )
        assert not unaligned["radar"]["layer"]["occupied"]
        api("/control", dict(mode="sensor", host=LOCAL, port=nav.server_address[1]))
        state = wait_for(
            lambda s: s.get("radar", {}).get("layer", {}).get("occupied") == 6
        )
        layer = state["radar"]["layer"]
        assert layer["aligned"] and layer["approaching"] == layer["receding"] == 2
        assert layer["echoes"] == 6 and state["mode"] == "sensor"
        (target,) = state["traffic"]["targets"]
        assert target["radar"] and target["alert"], target
        assert target["cpa_m"] < 0.1 and abs(target["tcpa_s"] - 10) < 0.1, target
        key = dict(session=state["session"], mmsi=target["mmsi"])
        api("/observation", dict(**key, sight="restricted"))

        def restricted(s):
            ships = s.get("traffic", {}).get("targets", [])
            return ships and ships[0]["rules"]["power"]["rule"] == "19"

        restricted_state = wait_for(restricted)
        target = restricted_state["traffic"]["targets"][0]
        assert target["rules"]["power"]["action"] == "no_port", target
        print(json.dumps(target["rules"]))
        api("/observation", dict(**key, clear=True))
        wait_for(lambda s: s.get("traffic", {}).get("targets") and not restricted(s))
        api("/radar", dict(action="disconnect"))
        assert "radar" not in api("/state")
        api("/control", dict(mode="stop"))
        print("PASS")


if __name__ == "__main__":
    main()
