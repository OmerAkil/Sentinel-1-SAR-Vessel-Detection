from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import expit


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


import json

ROOT = Path(__file__).resolve().parent
CFG = json.loads((ROOT / "context/architecture.json").read_text())


def nearest(a, b, radius):
    ans = np.full(len(a), -1, dtype=int)
    for i, near in enumerate(cKDTree(a).query_ball_tree(cKDTree(b), radius)):
        if near:
            ans[i] = min(near, key=lambda j: (((a[i] - b[j]) ** 2).sum(), j))
    return ans


def guard(state, water, missing):
    require(
        state.shape == water.shape == missing.shape and np.isin(state, [0, 1, 2]).all(),
        "Bad geography arrays",
    )
    require(water.dtype == missing.dtype == np.bool_, "Water and missing flags must be Boolean")
    return (state != 2) | water | missing


def shortlist(meta, a):
    count = meta["depth"]
    require(
        meta["gt"][1:3] == [10.0, 0.0] and meta["gt"][4:] == [0.0, -10.0],
        "Expected a 10 m north-up grid",
    )
    if "cxy" not in a:
        a["cxy"] = 2 * np.column_stack(
            [
                a["coutput_" + i].astype(float) + a["coffset_" + j]
                for i, j in [("row", "y"), ("col", "x")]
            ]
        )
        actual = expit(a["cobjectness_logit"].astype(float)) * expit(
            a["cvessel_logit"].astype(float)
        )
        require(
            np.allclose(actual, a["cscore"], atol=1e-14, rtol=0),
            "CircleNet order or heads disagree",
        )
    report = {}
    for k in "vc":
        rc = a[k + "xy"]
        score = a[k + "score"]
        require(
            rc.shape == (len(score), 2) and np.all((rc >= 0) & (rc < meta["shape"])),
            "Detector coordinates off grid",
        )
        require(np.isfinite(score).all() and np.all(np.diff(score) <= 0), "Detector order changed")
        if meta["geo"] == "state_grid":
            ij = np.floor(rc + 0.5).astype(int) // 5
            a[k + "C"] = a["state"][ij[:, 0], ij[:, 1]]
        state = a[k + "C"]
        valid = guard(state, a[k + "water"], a[k + "missing"])
        idx = np.flatnonzero(valid)[:count]
        require(len(idx) == count, "Not enough guarded proposals at frozen depth")
        if k + "ids" in a:
            require(
                np.array_equal(idx + 1, a[k + "ids"]),
                "Temporal measurements do not follow detector order",
            )
        a[k + "ids"] = idx + 1
        report[k] = dict(
            raw=len(score),
            kept_geography=int(valid.sum()),
            shortlisted=count,
            guard_water=int(((state == 2) & a[k + "water"]).sum()),
            guard_missing=int(((state == 2) & a[k + "missing"]).sum()),
        )
    return report


def units(a):
    v, c = a["vids"], a["cids"]
    x, y = a["vxy"][v - 1], a["cxy"][c - 1]
    i = nearest(x, y, CFG["pairing_pixels"])
    j = nearest(y, x, CFG["pairing_pixels"])
    pair = np.flatnonzero((i >= 0) & (j[i] == np.arange(len(v))))
    rest = np.setdiff1d(np.arange(len(c)), i[pair])
    vr = np.r_[np.arange(len(v)) + 1, np.zeros(len(rest), int)]
    cr = np.r_[np.zeros(len(v), int), rest + 1]
    cr[pair] = i[pair] + 1
    vi = np.where(vr, v[vr - 1], 0)
    ci = np.where(cr, c[cr - 1], 0)
    uid = np.where(vi, vi, ci + 100000)
    require(np.unique(uid).size == len(uid) and v.max() <= 100000, "Detector unit key collision")
    rc = np.where((vi > 0)[:, None], x[vr - 1], y[cr - 1])
    return vi, ci, vr, cr, uid, rc


def measurement(a, uid, vr, cr):
    if "h" in a:
        require(
            np.array_equal(a["h"][:, 0], a["cids"]) and np.array_equal(a["feature_uid"], uid),
            "Stored features have different keys",
        )
        signals = a["f"]
        heads = a["h"][:, 1:]
    else:

        def local(k):
            p, q, vh, vv = a[k + "local"].T
            return np.column_stack([vh, vv, (p + q) * 0.5, abs(p - q)])

        signals = np.where((vr > 0)[:, None], local("v")[vr - 1], local("c")[cr - 1])
        heads = np.column_stack([a["cobjectness_logit"], a["cvessel_logit"]])[a["cids"] - 1].astype(
            float
        )
    require(
        signals.shape == (len(vr), 4) and np.isfinite(signals).all() and np.isfinite(heads).all(),
        "Incomplete temporal inputs",
    )
    return signals, heads


def pair_scores(fields, n, pool):
    local = np.ones(len(next(iter(fields.values()))), int)
    global_ = local.copy()
    for k, y in fields.items():
        i = np.flatnonzero(np.isfinite(y))
        require(len(i) == n and len(pool[k]) == 5406, "Score depths changed")
        rank = np.full(len(y), n)
        rank[i[np.argsort(-y[i], kind="stable")]] = np.arange(n) + 1
        local *= rank
        global_ *= np.where(np.isfinite(y), np.maximum(5406 - np.searchsorted(pool[k], y), 1), 5406)
    return n**2 / local, 5406**2 / global_


def contrast(pixels):
    # Either [batch, VV/VH, 49,7,7] around the 7 by 7 lattice, or complete native chips.
    if pixels.shape[1:] == (2, 81, 81):
        pixels = np.stack(
            [
                pixels[:, :, i - 3 : i + 4, j - 3 : j + 4]
                for i in range(10, 71, 10)
                for j in range(10, 71, 10)
            ],
            axis=2,
        )
    require(pixels.shape[1:] == (2, 49, 7, 7) and np.isfinite(pixels).all(), "Bad radar windows")
    maxima = pixels.astype(np.float16).max((3, 4)).astype(float)
    return maxima[:, :, 24] - np.median(np.delete(maxima, 24, axis=2), axis=2)


def score(meta, a, info):
    v, c, vr, cr, uid, rc = units(a)
    feats, heads = measurement(a, uid, vr, cr)

    def take(z, i):
        return np.where(i > 0, z[i - 1], np.nan)

    logit = take(a["vscore"], v).astype(float)
    circle = take(a["cscore"], c)
    ob, cl = [take(q, cr) for q in heads.T]
    require(
        np.allclose(expit(ob) * expit(cl), circle, equal_nan=True, rtol=0, atol=5e-15),
        "Mismatched CircleNet head probabilities",
    )
    d = CFG["dated"]
    model = CFG["direct"]
    pool = dict(np.load(ROOT / "context/gulf.npz"))
    z = np.clip((np.column_stack([logit, feats]) - d["mean"]) / d["scale"], -3, 3)
    dated = z @ d["coef"] + d["intercept"]
    _, fixed = pair_scores({"dated": dated, "circle": circle}, len(heads), pool)
    local, pooled = pair_scores({"logit": logit, "ob": ob}, len(heads), pool)
    f = dict(zip(["vh", "vv", "avg", "span"], feats.T))
    f.update(cl=cl, log_response=np.log(np.minimum(local, pooled)))
    y = np.full(len(v), model["b"][0])
    for j, name in enumerate(model["features"]):
        value = (f[name] - model["mean"][j]) / model["sd"][j]
        if name != "log_response":
            value = np.clip(value, -3, 3)
        y += np.nan_to_num(value, nan=0.0) * model["b"][j + 1]
    direct = expit(y) * (f["log_response"] > 0)

    def at(k):
        return np.where(v > 0, a["v" + k][v - 1], a["c" + k][c - 1])

    row, col = rc.T
    gt = meta["gt"]
    route = np.select([(v > 0) & (c > 0), v > 0], ["pair", "V"], default="C")
    pix = at("pixel")
    site = np.array([meta["scene"] + ("-V" if vi else "-C") + str(p) for vi, p in zip(v, pix)])
    require(len(set(site)) == len(site), "Site key collision")
    out = dict(
        site=site,
        route=route,
        v2_rank=v,
        circle_rank=c,
        circle_pixel=np.where(c > 0, a["cpixel"][c - 1], -1),
        row=row,
        col=col,
        epsg=np.full(len(v), meta["epsg"]),
        x=gt[0] + (col + 0.5) * 10,
        y=gt[3] - (row + 0.5) * 10,
        geo_state=at("C"),
        water_guard=at("water"),
        missing_guard=at("missing"),
        vh_db=f["vh"],
        vv_db=f["vv"],
        history_mean_db=f["avg"],
        history_span_db=f["span"],
        fixed_score=fixed,
        direct_score=direct,
        fixed=fixed >= CFG["fixed_cut"],
        direct=direct >= CFG["direct_cut"],
    )
    out["broad"] = out["fixed"] | out["direct"]
    return out, info


def singles(a):
    return a["broad"] & (a["route"] != "pair")


def filter_reports(a, scores, cores):
    mask = singles(a)
    n = len(mask)
    require(
        scores.shape == (int(mask.sum()), 10) and np.all((scores >= 0) & (scores <= 1)),
        "Incomplete classifier",
    )
    votes = np.full(n, -1)
    votes[mask] = (scores > 0.5).sum(1)
    a["votes"] = np.where(mask, votes.astype(str), "")
    keep = a["after_type"] = a["broad"] & (~mask | (votes > 0))
    delta = np.full((n, 2), np.nan)
    delta[mask & keep] = contrast(cores[keep[mask]])
    a["contrast_vv_db"], a["contrast_vh_db"] = delta.T
    a["retained"] = keep & (~mask | (delta.max(1) >= CFG["contrast_db"]))
    a["radar_decision"] = np.select(
        [~a["broad"], ~keep, ~a["retained"], a["route"] == "pair"],
        ["outside_broad", "type_rejection", "low_contrast", "protected_pair"],
        default="passed_single",
    )
