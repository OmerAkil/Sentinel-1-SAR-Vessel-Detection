"""Shared, georeferenced results for fresh inputs. No reference labels."""

import base64
import csv
import json
import struct
import zlib

import numpy as np
from pyproj import Transformer

from .v2 import ASSETS, check, sha


def primitive(v):
    return v.item() if isinstance(v, np.generic) else v


def serial(value):
    return json.dumps(value, allow_nan=False, default=primitive, separators=(",", ":"))


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as out:
        w = csv.DictWriter(out, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def table(path, columns):
    def row(record):
        for k, v in zip(columns, record):
            v = primitive(v)
            yield k, None if isinstance(v, float) and not np.isfinite(v) else v

    check(len(set(map(len, columns.values()))) == 1, "Inconsistent output column lengths")
    write_csv(path, list(columns), (dict(row(r)) for r in zip(*columns.values())))


def backdrop(scene):
    # A small preview of the observed VV channel, independent of inference.
    ratio = min(1.0, 1640 / max(scene.width, scene.height))
    h, w = [max(1, round(d * ratio)) for d in (scene.height, scene.width)]
    a = scene.data[0].read(1, masked=True, out_dtype="float32", out_shape=(h, w)).filled(-32768.0)
    good = np.isfinite(a) & (a != -32768.0)
    if scene.units == "power":
        good &= a > 0
        a[good] = 10 * np.log10(a[good])
    v = np.zeros((h, w), "u1")
    if good.any():
        lo, hi = np.percentile(a[good], [2, 99.5])
        v[good] = np.clip(20 + 190 * (a[good] - lo) / max(hi - lo, 0.01), 15, 235).astype("u1")

    def chunk(key, data):
        return struct.pack(">I", len(data)) + key + data + struct.pack(">I", zlib.crc32(key + data))

    data = b"".join(b"\0" + line.tobytes() for line in v)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(data))
        + chunk(b"IEND", b"")
    )
    return base64.b64encode(png).decode("ascii")


FIELDS = "site row col epsg x y longitude latitude route v2_rank circle_rank v2_logit votes decision".split()


def export(dest, scene, results, summary):
    tr = Transformer.from_crs(scene.epsg, 4326, always_xy=True)
    back = Transformer.from_crs(4326, scene.epsg, always_xy=True)
    features = []
    for p in results:
        r, c = p["row"], p["col"]
        check(0 <= r < scene.height and 0 <= c < scene.width, "Invalid report position")
        x = scene.transform.c + (c + 0.5) * scene.transform.a
        y = scene.transform.f + (r + 0.5) * scene.transform.e
        lon, lat = tr.transform(x, y, errcheck=True)
        a, b = back.transform(lon, lat, errcheck=True)
        check(np.hypot(x - a, y - b) < 0.001, "Coordinate round trip failed")
        p.update(epsg=scene.epsg, x=x, y=y, longitude=lon, latitude=lat)
        features.append(
            dict(
                type="Feature",
                id=p["site"],
                properties=p,
                geometry=dict(type="Point", coordinates=[lon, lat]),
            )
        )
    check(len({p["site"] for p in results}) == len(results), "Duplicate keys")
    write_csv(dest / "inventory.csv", FIELDS, results)
    (dest / "reports.geojson").write_text(
        serial(dict(type="FeatureCollection", features=features)), encoding="utf8"
    )
    payload = dict(
        w=scene.width,
        h=scene.height,
        epsg=scene.epsg,
        mode=summary["mode"],
        resampled=scene.resampled,
        geo=summary["geography"],
        points=results,
        preview=backdrop(scene),
    )
    html = (
        (ASSETS / "view.html")
        .read_text(encoding="utf8")
        .replace("__PAYLOAD__", serial(payload).replace("<", r"\u003c"))
    )
    (dest / "map.html").write_text(html, encoding="utf8")
    with (dest / "inventory.csv").open(newline="") as f:
        check(sum(1 for _ in csv.DictReader(f)) == len(results), "Incomplete CSV")
    check(
        len(json.loads((dest / "reports.geojson").read_bytes())["features"]) == len(results),
        "Incomplete GeoJSON",
    )
    summary["reports"] = len(results)
    summary["output_sha256"] = {p.name: sha(p) for p in sorted(dest.iterdir()) if p.is_file()}
