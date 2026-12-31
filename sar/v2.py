"""Portable V2 inference. All indices refer to the native working grid."""

import hashlib
import json
from pathlib import Path

import numpy as np


ASSETS = Path(__file__).resolve().parent / "assets"
CUTOFF = 0.08335065841674805
WEIGHT_HASH = "58af3755e5d375de9d1a701cfc011904b4018cfba771bb2396b1b82023b79609"
META = json.loads((ASSETS / "model_metadata.json").read_bytes())
PEAK_DTYPE = np.dtype([("row", "i4"), ("col", "i4"), ("logit", "f4")])


def check(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def model():
    from .torch_v2 import V2, numerical_policy

    check(sha(ASSETS / "model_weights.npz") == WEIGHT_HASH, "V2 model checksum failed")
    numerical_policy()
    net = V2()
    with np.load(ASSETS / "backend_reference.npz", allow_pickle=False) as ref:
        actual = net.logits(ref["input"])
        err = float(np.max(np.abs(actual - ref["expected"])))
        check(err < 2e-4, "V2 numerical reference check failed")
        check(np.array_equal(actual, net.logits(ref["input"])), "V2 repeatability check failed")
    return net.logits, err


def normalize(db, valid):
    norm = META["normalization"]
    x = np.zeros((3, *valid.shape), np.float32)
    for i in range(2):
        x[i] = (np.clip(db[i], *norm["clip_db"]) - norm["mean_db"][i]) / norm["std_db"][i]
        x[i, ~valid] = 0
    x[2] = valid
    return x


def maxima(score, radius):
    """11x11 local maxima; earlier source row then column wins equal scores."""
    h, w = score.shape
    nr, nc = h - 2 * radius, w - 2 * radius
    check(nr > 0 and nc > 0, "Missing peak-search halo.")
    horizontal = score[:, radius : radius + nc].copy()
    earlier = score[radius : radius + nr, :nc].copy()
    for k in range(2 * radius + 1):
        if k != radius:
            np.maximum(horizontal, score[:, k : k + nc], out=horizontal)
        if k < radius:
            np.maximum(earlier, score[radius : radius + nr, k : k + nc], out=earlier)
    highest = horizontal[radius : radius + nr].copy()
    for k in range(2 * radius + 1):
        if k != radius:
            np.maximum(highest, horizontal[k : k + nr], out=highest)
        if k < radius:
            np.maximum(earlier, horizontal[k : k + nr], out=earlier)
    centre = score[radius : radius + nr, radius : radius + nc]
    return np.isfinite(centre) & (centre == highest) & (centre > earlier)


def top_peaks(pool, limit):
    if len(pool) <= limit:
        return pool
    boundary = np.partition(pool["logit"], len(pool) - limit)[len(pool) - limit]
    high = pool[pool["logit"] > boundary]
    tied = pool[pool["logit"] == boundary]
    order = np.lexsort((tied["col"], tied["row"]))
    return np.concatenate((high, tied[order[: limit - len(high)]]))


def complete(valid):
    """For each centre at least 50 pixels inside, require both bands across 101x101."""
    a = np.zeros((valid.shape[0] + 1, valid.shape[1] + 1), np.int32)
    np.cumsum(valid, axis=1, dtype=np.int32, out=a[1:, 1:])
    np.cumsum(a[1:, 1:], axis=0, dtype=np.int32, out=a[1:, 1:])
    return (a[101:, 101:] - a[:-101, 101:] - a[101:, :-101] + a[:-101, :-101]) == 10201


def scan(source, domain, limit=64000):
    """Keep the original 256x512 inference tiles, phase, context and deterministic peak order."""
    predict, err = model()
    h, w = source.height, source.width
    check(min(h, w) > 100, "The scene must be at least 101 by 101 pixels.")
    pool = np.empty(0, PEAK_DTYPE)
    nvalid = npeak = tiles = 0
    for strip, y in enumerate(range(50, h - 50, 256)):
        end_y = min(h - 50, y + 256)
        batches = []
        # Read a single strip once. The 5-pixel peak-search halo also needs complete windows.
        sy = max(0, y - 55)
        slab = source.read(sy, min(h, end_y + 55), 0, w)
        valid = np.all(np.isfinite(slab) & (slab != -32768), axis=0)
        for x in range(50, w - 50, 512):
            end_x = min(x + 512, w - 50)
            lx = max(0, x - 55)
            rx = min(w, end_x + 55)
            good = complete(valid[:, lx:rx])
            dy, dx = sy + 55 - y, lx + 55 - x
            eligible = np.zeros((end_y - y + 10, end_x - x + 10), np.bool_)
            eligible[dy : dy + len(good), dx : dx + good.shape[1]] = good
            centre = eligible[5:-5, 5:-5]
            if domain is not None:
                domain[y:end_y, x:end_x] = centre
            count = int(centre.sum())
            nvalid += count
            if not count:
                continue
            y0 = ((y - 32) // 4) * 4
            y1 = ((end_y + 35) // 4) * 4
            x0 = ((x - 32) // 4) * 4
            x1 = ((end_x + 35) // 4) * 4
            tile = normalize(slab[:, y0 - sy : y1 - sy, x0:x1], valid[y0 - sy : y1 - sy, x0:x1])
            scores = predict(tile)
            tiles += 1
            patch = scores[y - 5 - y0 : end_y + 5 - y0, x - 5 - x0 : end_x + 5 - x0].copy()
            check(
                patch.shape == eligible.shape and np.isfinite(patch[eligible]).all(),
                "Model produced invalid scores",
            )
            patch[~eligible] = -np.inf
            rr, cc = np.nonzero(maxima(patch, 5))
            p = np.empty(len(rr), PEAK_DTYPE)
            p["row"], p["col"], p["logit"] = rr + y, cc + x, patch[rr + 5, cc + 5]
            npeak += len(p)
            if len(p):
                batches.append(p)
        if batches:
            pool = top_peaks(np.concatenate([pool, *batches]), limit)
        if strip % 6 == 0 or end_y == h - 50:
            print(f"V2 scan {100 * (end_y - 50) / (h - 100):.0f}% | {tiles} tiles", flush=True)
    check(nvalid > 0, "No complete 101 x 101 pixel windows with valid VV and VH data")
    order = np.lexsort((pool["col"], pool["row"], -pool["logit"]))
    return pool[order], dict(
        eligible_centres=nvalid,
        tiles=tiles,
        local_peaks=npeak,
        bank_count=len(order),
        bank_truncated=npeak > len(order),
        v2_reference_max_error=err,
        model_sha256=WEIGHT_HASH,
    )
