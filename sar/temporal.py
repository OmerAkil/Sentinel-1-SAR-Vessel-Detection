"""Exact product discovery or explicitly staged local RTC sources."""

import json
import re
from datetime import datetime
from pathlib import Path

import rasterio as rio
from rasterio.warp import transform_bounds

from . import catalogue, ranges, rtc, source
from .v2 import check

ROOT = Path(__file__).resolve().parent
PATTERN = r"S1[AB]_IW_GRDH_1SDV_\d{8}T\d{6}_\d{8}T\d{6}_\d{6}_[A-F0-9]{6}_[A-F0-9]{4}"


def discover(grid, args):
    sid = args.scene_id
    product = args.product
    if not product and args.safe:
        product = (
            args.safe.parent.stem if args.safe.name.lower() == "manifest.safe" else args.safe.stem
        )
        if product.endswith(".SAFE"):
            product = product[:-5]
    if args.archive and not sid:
        hit = re.search(r"[0-9a-f]{16}p", args.archive.name)
        if hit:
            sid = hit[0]
    index = catalogue.index()
    ref = (
        next((r for r in index if r["scene_id"] == sid), None)
        if sid
        else next((r for r in index if r["sentinel_product"] == product), None)
    )
    if sid:
        check(ref is not None, "Unknown public ID. For an external input use --product alone.")
    if ref:
        check(not product or ref["sentinel_product"] == product, "Product and scene ID disagree")
        product = ref["sentinel_product"]
        sid = ref["scene_id"]
    check(
        product and re.fullmatch(PATTERN, product),
        "Provide --scene-id for xView3 or --product for an exact S1A/B IW GRDH 1SDV acquisition.",
    )
    if ref is None:
        sid = product
        start = datetime.strptime(product.split("_")[4], "%Y%m%dT%H%M%S")
        x, _, _, y, _, _ = grid["geotransform"]
        bounds = transform_bounds(
            grid["epsg"], 4326, x, y - grid["height"] * 10, x + grid["width"] * 10, y
        )
        ref = dict(
            scene_id=sid,
            start_utc=start.strftime("%Y-%m-%dT%H:%M:%SZ"),
            sentinel_product=product,
            platform="Sentinel-1" + product[2],
            absolute_orbit=int(product.split("_")[6]),
            **dict(zip(("west", "south", "east", "north"), map(str, bounds))),
        )
    record = json.loads((ROOT / "catalog_snapshots.json").read_bytes()).get(sid)
    if args.rtc:
        layers = local_layers(grid, product, args.rtc)
        record = None
    elif record:

        def get(row, lag):
            return dict(scene_id=sid, lag=lag, status="ok", items=record["rows"][str(lag)])

        layers, _ = source.discover(ref, get)
    else:
        check(args.online, "Enable online access or supply local RTC files")
        if "relative_orbit" not in ref:
            from . import stac

            items = stac.query(ref, 0)["items"]
            exact = [i for i in items if i["product"] == product]
            check(len(exact) == 1, "Exact RTC product unavailable in the catalogue")
            props = exact[0]["props"]
            ref.update(
                relative_orbit=props["sat:relative_orbit"],
                flight_direction=props["sat:orbit_state"],
            )
        layers, _ = source.discover(ref)
    source.grid_check(grid, layers)
    return sid, layers, record


def local_layers(grid, product, root):
    # The local manifest identifies the exact list of slices at each offset.
    doc = json.loads((root / "products.json").read_bytes())
    check(doc["0"] == [product], "Local target product mismatch")
    layers = {}
    for day in (0, 12, 24):
        names = doc[str(day)]
        check(
            0 < len(names) < 128 and len(set(names)) == len(names),
            "Missing or repeated local RTC product",
        )
        items = []
        for name in sorted(names):
            check(
                re.fullmatch(PATTERN, name)
                and name[:3] == product[:3]
                and int(name.split("_")[6]) == int(product.split("_")[6]) - 175 * (day // 12),
                "RTC platform or orbit mismatch",
            )
            when = lambda p: datetime.strptime(p.split("_")[4], "%Y%m%dT%H%M%S")
            check(
                abs((when(product) - when(name)).total_seconds() - 86400 * day) <= 120,
                "RTC time mismatch",
            )
            item = dict(product=name)
            with rio.open(rtc.image_path(root, item, "vh"), driver="GTiff") as ds:
                check(ds.crs.to_epsg() == grid["epsg"], "Local RTC zone mismatch")
                item["props"] = {
                    "proj:epsg": grid["epsg"],
                    "proj:shape": list(ds.shape),
                    "proj:transform": list(ds.transform),
                }
            for band in ["vv", "vh"] if day == 0 else ["vh"]:
                rtc.open_file(item, band, root).close()
            items.append(item)
        layers[day] = items
    return layers


def sample(layers, record, xy, args, work, stats):
    if args.rtc:
        folder = args.rtc
    else:
        check(args.online, "No online access selected")
        client = ranges.Remote()
        spec = source.plan(layers, lambda url: source.version(url, client.api))
        if record:
            fields = ["product", "band", "lag_days", "bytes", "etag"]
            check(
                len(spec[0]) == len(record["checks"])
                and all(x[k] == y[k] for x, y in zip(spec[0], record["checks"]) for k in fields),
                "RTC object/version changed",
            )
        parts = work / "blocks"
        info = {}
        layouts, _ = ranges.stage(parts, xy, client, 4, info, spec, reserve=2**30)
        if record:
            check(
                info["prefix_sha256"] == [o["header_sha256"] for o in record["checks"]],
                "RTC header changed",
            )
        folder = work / "compact"
        ranges.pack(parts, folder, layouts, info, spec)
        stats["transfer"] = info
    cubes = []
    for lag in (24, 12, 0):
        a, b, _ = rtc.collect(layers[lag], xy, lag, folder)
        cubes.append((a, b))
    return cubes
