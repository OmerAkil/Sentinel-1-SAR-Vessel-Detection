"""Resolve same-platform layers, check native alignment, and pin versions before any selective reads."""

import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request

from . import acquire, catalogue, rtc, stac
from .frozen import require

ROOT = Path(__file__).resolve().parent


def discover(row, query=stac.query):
    with ThreadPoolExecutor(3) as pool:
        obs = dict(zip(catalogue.OFFSETS, pool.map(lambda lag: query(row, lag), catalogue.OFFSETS)))
    for lag, record in obs.items():
        require(
            record["status"] == "ok",
            "Metadata request at day -%s failed (%s)" % (lag, record["status"]),
        )
    layers = rtc.select(row, obs)
    require(all(0 < len(q) < 128 for q in layers.values()), "Source layer count")
    return layers, obs


def address(item, band):
    product = item["product"]
    require(
        re.fullmatch(
            r"S1[AB]_IW_GRDH_1SDV_\d{8}T\d{6}_\d{8}T\d{6}_\d{6}_[A-F0-9]{6}_[A-F0-9]{4}", product
        ),
        "Unexpected RTC identifier",
    )
    path = rtc.image_path(".", item, band).as_posix()
    url = item["urls"][band]
    require(
        re.fullmatch(
            re.escape(acquire.BASE) + r"\d{4}/\d{1,2}/\d{1,2}/IW/DV/" + re.escape(path), url
        ),
        "Unexpected RTC asset path",
    )
    return url, path


def version(url, api):
    stale = None
    for attempt in range(5):
        key = None
        try:
            key = api.key(stale)
            with api.access.open(
                Request(url + "?" + key, method="HEAD", headers={"Accept-Encoding": "identity"}),
                timeout=45,
            ) as reply:
                size = int(reply.headers["Content-Length"])
                tag = reply.headers["ETag"]
                require(
                    reply.status == 200
                    and 32768 < size < 2**32
                    and re.fullmatch(r'"[a-zA-Z0-9-]+"', tag),
                    "Unexpected file identity",
                )
                return size, tag
        except Exception as exc:
            code = getattr(exc, "code", 0)
            if isinstance(exc, HTTPError):
                exc.close()
            reason = str(code or type(exc).__name__)
            if code in (401, 403):
                stale = key
            if code in (400, 404) or attempt == 4:
                break
            time.sleep(2**attempt)
    raise RuntimeError("Cannot confirm RTC file version (" + reason + ")") from None


def plan(layers, head):
    tasks = [
        (d, item, b)
        for d in catalogue.OFFSETS
        for item in layers[d]
        for b in (["vv", "vh"] if d == 0 else ["vh"])
    ]

    def one(t):
        d, item, b = t
        url, path = address(item, b)
        size, tag = head(url)
        return dict(
            product=item["product"],
            band=b,
            lag_days=d,
            url=url,
            relative_path=path,
            bytes=size,
            etag=tag,
        )

    with ThreadPoolExecutor(4) as pool:
        records = list(pool.map(one, tasks))
    require(len({m["url"] for m in records}) == len(records), "Repeated file")
    items = {i["product"]: i for group in layers.values() for i in group}
    return records, items, layers


def grid_check(grid, layers):
    p = layers[0][0]["props"]
    require(p["proj:epsg"] == grid["epsg"], "Native and target UTM zones differ")
    x, _, _, y, _, _ = grid["geotransform"]
    t = p["proj:transform"]
    h, w = p["proj:shape"]
    # Sanity check only. Do not alter the native origin or grid.
    require(
        min(grid["width"], grid["height"]) > 224
        and max(grid["width"], grid["height"]) < 100000
        and abs((x + 5 * grid["width"]) - (t[2] + 5 * w)) < 50000
        and abs((y - 5 * grid["height"]) - (t[5] - 5 * h)) < 50000,
        "Unexpected native footprint",
    )
