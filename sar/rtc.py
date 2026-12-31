"""Plan same-platform RTC layers, then read only the blocks touched by the scene shortlist."""

from collections import defaultdict
from pathlib import Path

import numpy as np
import rasterio as rio

from .catalogue import OFFSETS
from .frozen import require

ACCOUNT = "sentinel1euwestrtc"
BUCKET = "sentinel1-grd-rtc"
BASE = "https://" + ACCOUNT + ".blob.core.windows.net/" + BUCKET + "/"


def compatible(r, i, d):
    p = i["props"]
    return (
        p["platform"].upper() == r["platform"].upper()
        and p["sat:absolute_orbit"] == int(r["absolute_orbit"]) - 175 * (d // 12)
        and p["sat:relative_orbit"] == int(r["relative_orbit"])
        and p["sat:orbit_state"].upper() == r["flight_direction"].upper()
        and p["sar:instrument_mode"] == "IW"
        and set(p["sar:polarizations"]) == {"VV", "VH"}
        and p["proj:transform"][:2] == [10, 0]
        and p["proj:transform"][3:5] == [0, -10]
        and p["proj:epsg"] is not None
    )


def select(r, replies):
    options = {}
    for d in OFFSETS:
        j = replies[d]
        require(
            j["scene_id"] == r["scene_id"] and j["lag"] == d and j["status"] == "ok",
            "Catalogue incomplete",
        )
        options[d] = [i for i in j["items"] if compatible(r, i, d)]
    exact = [i for i in options[0] if i["product"] == r["sentinel_product"]]
    require(len(exact) == 1, "Exact target RTC unavailable")
    zone = exact[0]["props"]["proj:epsg"]
    out = {0: exact}
    for d in [12, 24]:
        group = [i for i in options[d] if i["props"]["proj:epsg"] == zone]
        require(len(group) > 0, "Missing compatible RTC at minus " + str(d) + " days")
        require(len(set(i["product"] for i in group)) == len(group), "Duplicate source")
        out[d] = sorted(group, key=lambda i: i["product"])
    return out


def image_path(root, item, pol):
    product = item["product"]
    require(
        pol in ("vv", "vh")
        and len(product) == 67
        and product.replace("_", "").isalnum()
        and product.startswith(("S1A_", "S1B_")),
        "Unexpected product identifier",
    )
    return Path(root) / product / "measurement" / ("iw-" + pol + ".rtc.tiff")


from rasterio.windows import Window


def open_file(item, pol, root):
    local = image_path(root, item, pol)
    p = item["props"]
    tr = p["proj:transform"]
    d = rio.open(local, driver="GTiff")
    try:
        require(
            d.count == 1
            and d.crs.to_epsg() == p["proj:epsg"]
            and d.transform.to_gdal() == (tr[2], 10, 0, tr[5], 0, -10),
            "Unexpected RTC georeferencing",
        )
        require(
            list(d.shape) == p["proj:shape"]
            and d.dtypes == ("float32",)
            and d.nodata == -32768
            and d.block_shapes[0] == (512, 512),
            "Unexpected RTC encoding",
        )
    except BaseException:
        d.close()
        raise
    return d


def requests(item, xy, radius):
    p = item["props"]
    tr = p["proj:transform"]
    h, w = p["proj:shape"]
    tasks = defaultdict(list)
    for i, (x, y) in enumerate(xy):
        r = int((tr[5] - y) // 10)
        c = int((x - tr[2]) // 10)
        r0, r1 = max(0, r - radius), min(h, r + radius + 1)
        c0, c1 = max(0, c - radius), min(w, c + radius + 1)
        if r1 <= r0 or c1 <= c0:
            continue
        for a in range(512 * (r0 // 512), r1, 512):
            for b in range(512 * (c0 // 512), c1, 512):
                u, v = max(a, r0), min(a + 512, r1)
                o, f = max(b, c0), min(b + 512, c1)
                tasks[a, b].append(
                    (
                        (
                            i,
                            slice(u - r + radius, v - r + radius),
                            slice(o - c + radius, f - c + radius),
                        ),
                        (slice(u - a, v - a), slice(o - b, f - b)),
                    )
                )
    return tasks


def block(d, a, b):
    return d.read(1, window=Window(b, a, min(d.width - b, 512), min(d.height - a, 512)))


def collect(rows, xy, lag, root):
    radius = 40 if not lag else 26
    bands = ["vv", "vh"] if lag == 0 else ["vh"]
    power = np.full((len(xy), len(bands), 2 * radius + 1, 2 * radius + 1), np.nan, np.float32)
    src = np.full(power.shape, -1, np.int8)
    count = 0
    for j, item in enumerate(rows):
        tasks = requests(item, xy, radius)
        if not tasks:
            continue
        for ch, pol in enumerate(bands):
            d = open_file(item, pol, root)
            for a, b in sorted(tasks):
                x = block(d, a, b)
                count += 1
                for (idx, slr, slc), sl in tasks[a, b]:
                    y = x[sl]
                    ok = np.isfinite(y) & (y > 0)
                    power[idx, ch, slr, slc][ok] = y[ok]
                    src[idx, ch, slr, slc][ok] = j
            d.close()
    return power, src, dict(blocks=count, finite=int(np.isfinite(power).sum()))
