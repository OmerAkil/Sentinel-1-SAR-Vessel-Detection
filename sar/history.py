"""Local georegistration and contrast extraction from measured samples."""

from collections import Counter

import numpy as np
from scipy.spatial import cKDTree

from . import link
from .frozen import require


def powerdb(x):
    with np.errstate(invalid="ignore", divide="ignore"):
        return 10 * np.log10(np.where(x > 0, x, np.nan).astype("f8"))


def getshift(A, B):
    if not link.valid(A).all() or not link.valid(B).all():
        return (0, 0, "missing")
    F, _ = link.surface(A, B)
    if F is None:
        return (0, 0, "undefined")
    v, h = map(link.peak, F)
    d = link.peak(F.mean(0))
    if np.abs([v, h, d]).max() == 15:
        return (0, 0, "edge")
    if abs(v - h).max() > 1:
        return (0, 0, "disagree")
    return (int(d[0]), int(d[1]), "clear")


def single(A, i, y, x):
    k = A.shape[-1] // 2
    a = A[i, 0, k - 11 : k + 12, k - 11 : k + 12]
    b = A[i, 0, k - 11 + y : k + 12 + y, k - 11 + x : k + 12 + x]
    return a[0, 0] >= 0 and (a == a[0, 0]).all() and (b == a[0, 0]).all()


def measure(a, r, c):
    pos = np.arange(len(a))
    k = a.shape[-1] // 2
    pieces = []
    for y in [-10, 0, 10]:
        for x in [-10, 0, 10]:
            pieces.append(
                np.maximum.reduce(
                    [
                        a[pos, k + y + i + r, k + x + j + c]
                        for i in range(-1, 2)
                        for j in range(-1, 2)
                    ]
                )
            )
    with np.errstate(invalid="ignore", divide="ignore"):
        z = 10 * np.log10(np.array(pieces, dtype=float))
    return z[4] - np.median(np.delete(z, 4, axis=0), axis=0), z[4]


def estimate(v, c, raw, cubes):
    n = len(v)
    require(len(c) == n and raw.shape == (n, 2, 81, 81), "Native input windows")
    require(len(cubes) == 3, "Expected three dates")
    for j, (val, src) in enumerate(cubes):
        require(
            val.shape == src.shape == ((2 * n, 2, 81, 81) if j == 2 else (2 * n, 1, 53, 53)),
            "RTC layout",
        )
        require(
            np.array_equal(src >= 0, np.isfinite(val)) and (val[src >= 0] > 0).all(),
            "Invalid power or source flags",
        )
    offsets = np.zeros((n * 2, 2), int)
    status = []
    for i in range(n):
        dr, dc, why = getshift(raw[i], powerdb(cubes[2][0][i]))
        if why == "clear" and not all(single(src, i, dr, dc) for _, src in cubes[:2]):
            why = "slice"
        if why == "clear":
            offsets[i] = dr, dc
        status.append(why)
    good = np.flatnonzero(np.array(status) == "clear")
    require(len(good) >= 3, "Fewer than three clear registration supports")
    tree = cKDTree(v[good])
    dist = tree.query(c, k=3)[0][:, 2]
    incoherent = 0
    for i, centre in enumerate(c):
        idx = np.asarray(tree.query_ball_point(centre, dist[i] + 1e-6), int)
        sq = ((v[good[idx]] - centre) ** 2).sum(1)
        use = good[idx[np.lexsort((idx, sq))[:3]]]
        dr, dc = np.median(offsets[use], axis=0).astype(int)
        if all(single(src, i + n, dr, dc) for _, src in cubes[:2]):
            offsets[i + n] = dr, dc
        else:
            incoherent += 1
    arrays = [cubes[0][0][:, 0], cubes[1][0][:, 0], cubes[2][0][:, 1], cubes[2][0][:, 0]]
    local = np.column_stack([measure(x, *offsets.T)[0] for x in arrays])
    nom = np.column_stack([measure(x, 0, 0)[0] for x in arrays])
    bad = ~(np.isfinite(nom) & np.isfinite(local))
    require(
        not bad.any(), "Missing nominal/aligned RTC at " + str(int(bad.any(1).sum())) + " sites"
    )
    return local, offsets, dict(registration=dict(Counter(status)), circle_incoherent=incoherent)
