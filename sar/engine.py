"""Frozen scene processing between full detector exports and the native classifier stage."""

import numpy as np

from .frozen import require


def depth(count):
    # Count 10 m eligible centres from the complete 101 by 101 dual-band mask.
    k = int(count) * 64 // 10000000
    require(0 < k <= 5406, "Outside calibrated rank-pool support")
    return k


def descriptor(sid, grid, count):
    return dict(
        scene=sid,
        depth=depth(count),
        shape=[grid["height"], grid["width"]],
        gt=grid["geotransform"],
        epsg=grid["epsg"],
        geo="state_grid",
    )


def banks(v, c):
    xy = v["rc"].astype(np.int64)
    cc = np.column_stack([c["output_row"], c["output_col"]]).astype(np.int64)
    a = dict(
        vxy=xy,
        vscore=v["score"],
        cxy=2 * (cc + np.column_stack([c["offset_y"], c["offset_x"]]).astype(float)),
    )
    a.update({"c" + k: c[k] for k in c})
    for k, loc in [("v", xy), ("c", cc)]:
        require(
            np.all((loc >= 0) & (loc < 100000)) and len(np.unique(loc, axis=0)) == len(loc),
            "Invalid pixel IDs",
        )
        a[k + "pixel"] = loc[:, 0] * 100000 + loc[:, 1]
    return a


def shortlist(meta, a, tiles):
    from . import frozen

    stats = frozen.shortlist(meta, a)
    for k in "vc":
        require(
            a[k + "score"][a[k + "ids"][-1] - 1] > a[k + "score"][-1],
            "Bank exhaustion or truncated tie",
        )
    return dict(detectors=stats, water_tiles=tiles)


def sites(a):
    return [a[k + "xy"][a[k + "ids"] - 1] for k in "vc"]


def finish(meta, a, stats, raw, rtc):
    from . import frozen, history

    v, c = sites(a)
    local, offsets, t = history.estimate(v, c, raw, rtc)
    a["vlocal"], a["clocal"] = np.split(local, 2)
    out, _ = frozen.score(meta, a, stats)
    stats.update(
        t,
        proposals=len(out["site"]),
        broad=int(out["broad"].sum()),
        singles=int(frozen.singles(out).sum()),
    )
    return out, local, offsets
