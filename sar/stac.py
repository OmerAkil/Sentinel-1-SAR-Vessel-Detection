"""Read public catalogues only. No scene table of preselected RTC files."""

import json
import time
from datetime import datetime, timedelta
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import urlopen


def link(r, lag):
    dt = datetime.strptime(r["start_utc"], "%Y-%m-%dT%H:%M:%SZ") - timedelta(days=lag)
    q = dict(
        collections="sentinel-1-rtc",
        datetime="/".join(
            (dt + timedelta(seconds=t)).strftime("%Y-%m-%dT%H:%M:%SZ") for t in (-120, 120)
        ),
        bbox=",".join(r[k] for k in ("west", "south", "east", "north")),
        limit=25,
    )
    return "https://planetarycomputer.microsoft.com/api/stac/v1/search?" + urlencode(q)


def query(r, lag):
    url = link(r, lag)
    out = dict(scene_id=r["scene_id"], lag=lag, url=url)
    for i in range(4):
        try:
            with urlopen(url, timeout=32) as f:
                data = json.load(f)
            if any(l["rel"] == "next" for l in data.get("links", [])):
                raise ValueError("truncated")
            items = []
            for rec in data["features"]:
                a = rec["assets"]
                p = rec["properties"]
                if not all(k in a for k in ("vv", "vh")):
                    continue
                urls = {k: a[k]["href"].split("?")[0] for k in ("vv", "vh")}
                prod = urls["vh"].split("/")[-3]
                if urls["vv"].split("/")[-3] != prod:
                    raise ValueError("mixed products")
                fields = [
                    "platform",
                    "sat:absolute_orbit",
                    "sat:relative_orbit",
                    "sat:orbit_state",
                    "sar:instrument_mode",
                    "sar:polarizations",
                    "proj:epsg",
                    "proj:shape",
                    "proj:transform",
                    "start_datetime",
                    "end_datetime",
                ]
                items.append(
                    dict(
                        product=prod,
                        props={k: p.get(k) for k in fields},
                        geometry=rec["geometry"],
                        urls=urls,
                    )
                )
            return dict(out, status="ok", items=sorted(items, key=lambda t: t["product"]))
        except Exception as e:
            err = "HTTP_" + str(e.code) if isinstance(e, HTTPError) else type(e).__name__
            if i < 3:
                time.sleep(1 + 2 * i)
    return dict(out, status=err, items=[])
