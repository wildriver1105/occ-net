"""S-57 exchange set to a small WGS84 routing overlay. No chart downloads."""

import json
import math
from pathlib import Path

import shapely as sh
from shapely.geometry import mapping, shape

FIELDS = {
    "M_COVR": ("CATCOV",),
    "TSSLPT": ("CATTSS", "ORIENT"),
    "FAIRWY": ("TRAFIC", "ORIENT"),
    "DEPARE": ("DRVAL1",),
    "DRGARE": ("DRVAL1",),
    **dict.fromkeys(
        (
            "TSEZNE",
            "TSELNE",
            "TSSCRS",
            "TSSRON",
            "ISTZNE",
            "LNDARE",
            "UNSARE",
            "PRCARE",
        ),
        (),
    ),
}


def geometry(layer, geom):
    if geom is None or geom.is_empty or not geom.is_valid:
        raise ValueError(f"{layer} 지오메트리 오류")
    kind = geom.geom_type.removeprefix("Multi")
    if kind != ("LineString" if layer == "TSELNE" else "Polygon"):
        raise ValueError(f"{layer} 도형 형식 오류")
    a, b, c, d = geom.bounds
    if not (-180 <= a <= c <= 180 and -90 <= b <= d <= 90 and c - a < 180):
        raise ValueError("WGS84 경위도 또는 날짜 변경선 확인")
    return sh.force_2d(geom)


def features(data):
    if (
        not isinstance(data, dict)
        or data.get("type") != "FeatureCollection"
        or "crs" in data
    ):
        raise ValueError("WGS84 GeoJSON FeatureCollection 필요")
    try:
        for f in data["features"]:
            p = f["properties"]
            layer = p["layer"]
            if layer not in FIELDS:
                raise ValueError(f"지원하지 않는 레이어 {layer}")
            attrs = {k: float(p[k]) for k in FIELDS[layer] if p.get(k) is not None}
            if not all(math.isfinite(v) for v in attrs.values()):
                raise ValueError("유효하지 않은 해도 속성")
            if layer == "M_COVR" and attrs.get("CATCOV") not in (1, 2):
                raise ValueError("M_COVR CATCOV 필요")
            yield layer, geometry(layer, shape(f["geometry"])), attrs
    except (
        KeyError,
        AttributeError,
        TypeError,
        IndexError,
        sh.errors.ShapelyError,
    ) as exc:
        raise ValueError("해도 레이어 및 도형 확인") from exc


def convert(paths):
    """Apply adjacent updates with GDAL, retaining per-cell coverage holes."""
    try:
        from pyogrio import list_layers
        from pyogrio.raw import read
    except ImportError as exc:
        raise ValueError("S-57 입력에는 uv sync --extra enc 가 필요합니다") from exc
    sources = []
    rows = []

    def add(layer, geom, attrs):
        rows.append(
            dict(
                type="Feature",
                geometry=mapping(geom),
                properties=dict(layer=layer, **attrs),
            )
        )

    for filename in paths:
        path = Path(filename)
        if path.suffix != ".000" or not path.is_file():
            raise ValueError("S-57 .000 기본 셀을 지정하세요")
        updates = sorted(
            int(f.suffix[1:]) for f in path.parent.glob(path.stem + ".[0-9][0-9][0-9]")
        )
        if updates != list(range(len(updates))):
            raise ValueError(f"{path.name} 해도 갱신 번호 누락")
        meta, _, _, cols = read(path, layer="DSID", UPDATES="APPLY")
        header = dict(zip(meta["fields"], (c[0] for c in cols)))
        edition = int(header["DSID_EDTN"])
        applied = int(header["DSID_UPDN"])
        if edition <= 0 or applied < updates[-1]:
            raise ValueError(f"{path.name} 폐기 또는 갱신 실패")
        sources.append(f"{path.stem} ed.{edition}/{applied} {header['DSID_ISDT']}")
        include, exclude = [], []
        for layer in list_layers(path)[:, 0]:
            if layer not in FIELDS:
                continue
            meta, _, geoms, cols = read(
                path, layer=layer, columns=list(FIELDS[layer]), UPDATES="APPLY"
            )
            if geoms is None:
                raise ValueError(f"{layer} 도형 누락")
            for i, g in enumerate(sh.from_wkb(geoms)):
                # Small islands may be encoded as points. Keep them as exclusions.
                if (
                    layer == "LNDARE"
                    and g is not None
                    and g.geom_type
                    in ("Point", "MultiPoint", "LineString", "MultiLineString")
                ):
                    g = g.buffer(0.0001)
                if (
                    layer in ("DEPARE", "DRGARE")
                    and g is not None
                    and g.geom_type.endswith("LineString")
                ):
                    continue
                g = geometry(layer, g)
                attrs = {
                    str(k): float(v[i])
                    for k, v in zip(meta["fields"], cols)
                    if v[i] is not None and math.isfinite(v[i])
                }
                if layer == "M_COVR":
                    if attrs.get("CATCOV") not in (1, 2):
                        raise ValueError("CATCOV 확인")
                    (include if attrs["CATCOV"] == 1 else exclude).append(g)
                else:
                    add(str(layer), g, attrs)
        if not include:
            raise ValueError(f"{path.name} M_COVR 누락")
        cover = sh.union_all(include)
        if exclude:
            cover = cover.difference(sh.union_all(exclude))
        add("M_COVR", geometry("M_COVR", cover), dict(CATCOV=1))
    return dict(type="FeatureCollection", source=" · ".join(sources), features=rows)


def load(path):
    path = Path(path)
    return convert([path]) if path.suffix == ".000" else json.loads(path.read_text())


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cells", nargs="+", type=Path)
    parser.add_argument("-o", "--output", required=True, type=Path)
    args = parser.parse_args()
    with args.output.open("x") as out:
        json.dump(convert(args.cells), out, allow_nan=False, separators=(",", ":"))
