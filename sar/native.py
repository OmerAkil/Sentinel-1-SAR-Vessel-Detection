import numpy as np

from .frozen import require


def sample_codes(b):
    # Sortable uint32 keys for finite float32. Ignore missing samples exactly as upstream.
    for y in range(0, b.YSize, 160):
        v = b.ReadAsArray(0, y, b.XSize, min(160, b.YSize - y))
        require(v.dtype == np.float32 and np.isfinite(v).all(), "Bad raster samples")
        raw = v[v != -32768].view(np.uint32)
        yield raw ^ np.where(raw >> 31, np.uint32(0xFFFFFFFF), np.uint32(0x80000000))


def limits(b):
    # Recover both exact bracketing order statistics without allocating a full-scene copy.
    hist = np.zeros(65536, dtype=np.int64)
    for x in sample_codes(b):
        hist += np.bincount((x >> 16).astype(np.int64), minlength=65536)
    n = int(hist.sum())
    require(n > 1, "No valid pixels")
    ranks = np.array([0.2, 99.8], np.float64) / 100 * (n - 1)
    j = np.stack([np.floor(ranks), np.ceil(ranks)], axis=1).astype(np.int64).ravel()
    c = np.cumsum(hist)
    hi = np.searchsorted(c, j, side="right")
    d = {k: np.zeros(65536, np.int64) for k in set(hi)}
    for x in sample_codes(b):
        top = x >> 16
        for k in d:
            d[k] += np.bincount((x[top == k] & 65535).astype(np.int64), minlength=65536)
    ords = []
    for k, j0 in zip(hi, j):
        require(d[k].sum() == hist[k], "Inconsistent pixel counts")
        low = np.searchsorted(np.cumsum(d[k]), j0 - c[k] + hist[k], side="right")
        key = (int(k) << 16) | int(low)
        ords.append(key ^ (0x80000000 if key >> 31 else 0xFFFFFFFF))
    pairs = np.array(ords, np.uint32).view(np.float32).reshape(2, 2)
    v = [float(np.percentile(pair, 100 * (rank % 1))) for pair, rank in zip(pairs, ranks)]
    require(v[0] < v[1], "Degenerate percentile scale")
    return n, v


def convert(raw, lim):
    # Original stack used legacy float32 array and scalar promotion.
    lo, hi = lim
    z = (raw - np.float32(lo)) * np.float32(255) / np.float32(hi - lo)
    z[raw == -32768] = 0
    return np.clip(z, 0, 255).astype(np.uint8)


class Band:
    def __init__(self, a):
        self.a = a
        self.YSize, self.XSize = a.shape

    def ReadAsArray(self, x, y, w, h):
        return self.a[y : y + h, x : x + w]


def extract(raw, rc):
    require(
        raw.ndim == 3 and raw.shape[0] == 2 and raw.dtype == np.float32, "Incorrect native bands"
    )
    pts = np.floor(rc + 0.5).astype(int)
    require(np.all(pts >= 112) and np.all(pts <= np.array(raw.shape[1:]) - 112), "Incomplete chip")
    chips = np.empty((len(pts), 2, 224, 224), np.uint8)
    core = np.empty((len(pts), 2, 81, 81), np.float32)
    ranges = []
    for k in (0, 1):
        n, lim = limits(Band(raw[k]))
        ranges.append(dict(valid=n, stretch=lim))
        for i in np.argsort(pts[:, 0], kind="stable"):
            r, c = pts[i]
            field = raw[k, r - 112 : r + 112, c - 112 : c + 112]
            chips[i, k] = convert(field, lim)
            core[i, k] = field[72:153, 72:153]
    return chips, core, ranges
