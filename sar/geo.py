"""Build the geographic mask in a fresh grid from public source maps."""

import json
import math
import tempfile
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import rasterio as rio
from pyproj import Transformer
from rasterio.features import rasterize
from rasterio.windows import Window
from scipy.ndimage import distance_transform_edt

from .v2 import ASSETS, check, sha

SOURCES = {r["file"]: r for r in json.loads((ASSETS / "maps.json").read_bytes())}


def file_for(folder, name, online):
    path = folder / name
    if name not in SOURCES:
        check(
            name.startswith("extent_") and path.is_file(),
            f"Missing unregistered water tile {name}. Supply the matching JRC extent GeoTIFF in the maps folder.",
        )
        print("Additional local JRC tile", name, "SHA-256", sha(path), flush=True)
        return path
    rec = SOURCES[name]
    if not path.exists() and online:
        folder.mkdir(parents=True, exist_ok=True)
        print(f"Retrieving {name}", flush=True)
        with tempfile.TemporaryDirectory(dir=folder) as wd:
            part = Path(wd) / name
            with urlopen(rec["url"], timeout=120) as src, part.open("xb") as f:
                while chunk := src.read(1024**2):
                    f.write(chunk)
                    check(f.tell() <= rec["bytes"], "Unexpected map file size")
            check(sha(part) == rec["sha256"], "Downloaded map does not match " + name)
            if not path.exists():
                part.rename(path)
    check(
        path.is_file(), f"Missing map {name}. Use --online to fetch pinned inputs or supply --maps."
    )
    check(
        path.stat().st_size == rec["bytes"] and sha(path) == rec["sha256"],
        "Map checksum mismatch " + name,
    )
    return path


def near(mask, threshold):
    # Tiled exact Euclidean distance tests keep memory bounded on large footprints.
    out = np.zeros_like(mask)
    halo = math.ceil(threshold) + 1
    h, w = mask.shape
    for row in range(0, h, 1024):
        y = max(0, row - halo)
        for col in range(0, w, 1024):
            x = max(0, col - halo)
            block = mask[y : row + 1024 + halo, x : col + 1024 + halo]
            if not block.any():
                continue
            target = out[row : row + 1024, col : col + 1024]
            if block.all():
                target[:] = True
            else:
                dist = distance_transform_edt(~block)
                target[:] = (
                    dist[row - y : row - y + target.shape[0], col - x : col - x + target.shape[1]]
                    <= threshold
                )
    return out


def state_map(g, folder, online):
    import shapely
    from pyogrio.raw import read

    cfg = json.loads((ASSETS / "model_c.json").read_bytes())
    coast = file_for(folder, "gshhg.zip", online)
    ports = file_for(folder, "ports.geojson", online)
    x, _, _, y, _, _ = g["geotransform"]
    m = cfg["cell_m"]
    halo = (
        math.ceil(max(cfg[k] for k in ("port_buffer_m", "coast_buffer_m", "river_buffer_m")) / m)
        + 3
    )
    shape = tuple(math.ceil(g[k] * 10 / m) + 2 * halo for k in ("height", "width"))
    west, north = x - halo * m, y + halo * m
    east, south = west + shape[1] * m, north - shape[0] * m
    t = rio.Affine(m, 0, west, 0, -m, north)
    project = Transformer.from_crs(4326, g["epsg"], always_xy=True)
    back = Transformer.from_crs(g["epsg"], 4326, always_xy=True)
    ll = [back.transform(a, b) for a in np.linspace(west, east, 17) for b in (south, north)]
    ll.extend(back.transform(a, b) for a in (west, east) for b in np.linspace(south, north, 17))
    bounds = (*tuple(np.min(ll, 0) - 0.05), *tuple(np.max(ll, 0) + 0.05))
    check(
        bounds[2] - bounds[0] < 180,
        "Split scenes crossing the date line before geographic screening",
    )
    box = shapely.box(*bounds)

    def burn(path, out, value):
        raw = read(path, bbox=bounds, columns=[])[2]
        if len(raw) == 0:
            return
        geoms = shapely.intersection(shapely.from_wkb(raw), box)
        geoms = geoms[~shapely.is_empty(geoms)]
        if len(geoms) == 0:
            return
        geoms = shapely.transform(
            geoms, lambda coords: np.column_stack(project.transform(*coords.T))
        )
        rasterize(
            ((s, value) for s in geoms), out=out, transform=t, all_touched=True, skip_invalid=False
        )

    def close(layer, key):
        return near(layer, cfg[key] / m + math.sqrt(2))

    base = np.zeros(shape, "uint8")
    prefix = "/vsizip/" + coast.resolve().as_posix() + "/"
    for n in range(1, 5):
        burn(prefix + f"GSHHS_shp/f/GSHHS_f_L{n}.shp", base, n % 2)
    land = base.astype(bool)
    risk = close(~land, "coast_buffer_m") & close(land, "coast_buffer_m")
    base.fill(0)
    for n in range(1, 12):
        burn(prefix + f"WDBII_shp/f/WDBII_river_f_L{n:02d}.shp", base, 1)
    risk |= close(base.astype(bool), "river_buffer_m")
    base.fill(0)
    burn(ports, base, 1)
    risk |= close(base.astype(bool), "port_buffer_m")
    return np.where(risk, 0, np.where(land, 2, 1)).astype("uint8")[halo:-halo, halo:-halo].copy()


def tile(x, y):
    return (
        "extent_"
        + str(abs(x))
        + ("W" if x < 0 else "E")
        + "_"
        + str(abs(y))
        + ("S" if y < 0 else "N")
        + ".tif"
    )


def water(folder, locs, online):
    offsets = np.arange(-1, 2) * 0.00025
    pts = (locs[:, None, :] + np.array([(x, y) for y in offsets[::-1] for x in offsets])).reshape(
        -1, 2
    )
    ids = 10 * np.column_stack([np.floor(pts[:, 0] / 10), np.ceil(pts[:, 1] / 10)]).astype(int)
    result = np.full(len(pts), -1, np.int16)
    names = []
    for ox, oy in np.unique(ids, axis=0):
        name = tile(int(ox), int(oy))
        names.append(name)
        sel = np.flatnonzero((ids[:, 0] == ox) & (ids[:, 1] == oy))
        with rio.open(file_for(folder, name, online)) as ds:
            check(
                ds.shape == (40000, 40000)
                and ds.crs.to_epsg() == 4326
                and ds.transform == rio.Affine(0.00025, 0, ox, 0, -0.00025, oy),
                "Unexpected JRC grid",
            )
            col = np.floor((pts[sel, 0] - ox) / 0.00025).astype(int)
            row = np.floor((pts[sel, 1] - oy) / -0.00025).astype(int)
            check(
                ((col >= 0) & (row >= 0) & (col < 40000) & (row < 40000)).all(),
                "JRC index outside source",
            )
            bh, bw = ds.block_shapes[0]
            keys = (row // bh) * 40001 + col // bw
            order = np.argsort(keys)
            for ix in np.split(order, np.flatnonzero(np.diff(keys[order])) + 1):
                r, c = row[ix], col[ix]
                a, b = int(r.min()), int(c.min())
                val = ds.read(1, window=Window(b, a, int(c.max()) - b + 1, int(r.max()) - a + 1))
                result[sel[ix]] = val[r - a, c - b]
    check(np.isin(result, [0, 1, 255]).all(), "Invalid surface-water classes")
    values = result.reshape(-1, 9)
    return (values == 1).any(1), (values == 255).any(1), names


def classify(grid, banks, folder, online):
    print("Building Model C geographic mask", flush=True)
    state = state_map(grid, folder, online)
    a = {"state": state}
    names = set()
    gt = grid["geotransform"]
    to_ll = Transformer.from_crs(grid["epsg"], 4326, always_xy=True)
    for k, rc in banks.items():
        ij = np.floor(rc + 0.5).astype(np.int64)
        st = state[ij[:, 0] // 5, ij[:, 1] // 5]
        mark = st == 2
        wet = np.zeros(len(st), bool)
        missing = wet.copy()
        if mark.any():
            rows, cols = ij[mark].T
            ll = np.column_stack(
                to_ll.transform(gt[0] + (cols + 0.5) * 10, gt[3] - (rows + 0.5) * 10)
            )
            wet[mark], missing[mark], files = water(folder, ll, online)
            names.update(files)
        a.update({k + "water": wet, k + "missing": missing, k + "C": st})
    return a, sorted(names)
