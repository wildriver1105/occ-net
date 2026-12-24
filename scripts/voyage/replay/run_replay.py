"""Run the extracted offline kit with the original video directory, Python 3.11+."""

import argparse
import hashlib
import json
import webbrowser
from pathlib import Path

import serve


def verify(path, digest):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"Checksum mismatch: {path.name}")


def run(source, port, no_browser):
    here = Path(__file__).resolve().parent
    for name, digest in json.loads((here / "manifest.json").read_text()).items():
        verify(here / name, digest)
    dataset = here / "data"
    session = json.loads((dataset / "session.json").read_text())
    assets = serve.files(dataset)
    # Serve only the verified assets in the kit, plus the named input clips.
    assets.pop("/map-style.json", None)
    for i, c in enumerate(session["clips"]):
        path = source / Path(c["name"]).name
        print("Checking video", i + 1, flush=True)
        verify(path, session["inputs"][c["name"]])
        assets[f"/clip/{i}.mp4"] = path
    assets["/water.geojson"] = dataset / "water.geojson.gz"
    serve.PORT = port
    with serve.ThreadingHTTPServer(("127.0.0.1", port), serve.Handler) as server:
        server.assets = assets
        server.offline = True
        url = f"http://127.0.0.1:{port}/"
        print(url, flush=True)
        if not no_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "source", type=Path, nargs="?", default=Path(__file__).resolve().parent
    )
    p.add_argument("--port", type=int, default=8792)
    p.add_argument("--no-browser", action="store_true")
    run(**vars(p.parse_args()))
