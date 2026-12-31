"""Fixed tiling, overlap aggregation, global NMS and candidate ranking."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import ndimage


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def dump(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, values):
    if not values:
        return
    with Path(path).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(values[0]))
        w.writeheader()
        w.writerows(values)


def save_array(path, value):
    path = Path(path)
    temp = path.with_suffix(".partial.npy")
    with temp.open("wb") as f:
        np.save(f, value, allow_pickle=False)
    temp.replace(path)
    return {"file": path.name, "sha256": sha(path), "shape": list(value.shape)}


def complete101(common):
    a = np.pad(common.astype(np.int64), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    return (a[101:, 101:] - a[:-101, 101:] - a[101:, :-101] + a[:-101, :-101]) == 10201


def normalize(raw):
    valid = np.all(np.isfinite(raw) & (raw != -32768), axis=1)
    x = raw[:, [1, 0]].astype(np.float32, copy=True)
    x = np.where(valid[:, None], x, -20.0)
    x = 1 / (1 + np.exp(-np.clip((x + 20) * 0.18, -80, 80)))
    x = np.where(valid[:, None], x, 0)
    return np.ascontiguousarray(x, dtype=np.float32)


def window(side):
    x = np.arange(side, dtype=np.float32) + 0.5
    t = 1 - np.abs(x - side / 2) / (side / 2)
    return np.maximum(t[:, None] * t[None, :], np.float32(0.001))


class BandReader:
    def __init__(self, folder, state):
        self.folder = Path(folder)
        self.state = state
        self.maps = []
        expected = 0
        for b in state["bands"]:
            p = self.folder / b["file"]
            if sha(p) != b["sha256"]:
                raise ValueError("Finalized inference band checksum changed")
            a = np.load(p, mmap_mode="r", allow_pickle=False)
            if a.dtype != np.float32 or list(a.shape) != b["shape"] or b["start"] != expected:
                raise ValueError("Final band shape/origin mismatch")
            self.maps.append((expected, expected + a.shape[1], a))
            expected += a.shape[1]
        self.height = expected
        self.width = state["output_shape"][1]
        if self.height != state["output_shape"][0]:
            raise ValueError("Incomplete final map coverage")

    def read(self, start, stop, channel=None):
        shape = (stop - start, self.width) if channel is not None else (6, stop - start, self.width)
        out = np.empty(shape, np.float32)
        for top, bottom, a in self.maps:
            y0, y1 = max(top, start), min(bottom, stop)
            if y1 <= y0:
                continue
            if channel is None:
                out[:, y0 - start : y1 - start] = a[:, y0 - top : y1 - top]
            else:
                out[y0 - start : y1 - start] = a[channel, y0 - top : y1 - top]
        return out

    def close(self):
        for _, _, a in self.maps:
            a._mmap.close()
        self.maps = []


def aggregate(
    folder,
    identity,
    height,
    width,
    predict,
    side=768,
    step=512,
    batch=2,
    after_commit=None,
    logger=print,
):
    """Immutable finalized bands plus one atomic carry checkpoint; replay-safe."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "map_state.json"
    ho, wo = (height + 1) // 2, (width + 1) // 2
    origins = list(range(0, height, step))
    xs = list(range(0, width, step))
    if path.is_file():
        state = json.loads(path.read_text())
        if (
            state["identity"] != identity
            or state["native_shape"] != [height, width]
            or state["side"] != side
            or state["step"] != step
            or state["batch"] != batch
        ):
            raise ValueError("Changed inference checkpoint identity")
        for rec in state["bands"]:
            if sha(folder / rec["file"]) != rec["sha256"]:
                raise ValueError("Changed completed band")
    else:
        state = {
            "identity": identity,
            "native_shape": [height, width],
            "output_shape": [ho, wo],
            "side": side,
            "step": step,
            "batch": batch,
            "next_strip": 0,
            "bands": [],
            "carry": None,
            "tiles": 0,
            "status": "partial",
        }
    weights = window(side // 2)
    for index in range(state["next_strip"], len(origins)):
        top = origins[index]
        start = top // 2
        length = min(side // 2, ho - start)
        accum = np.zeros((7, length, wo), np.float32)
        previous = state.get("carry")
        if previous:
            p = folder / previous["file"]
            if sha(p) != previous["sha256"]:
                raise ValueError("Changed carry checkpoint")
            carry = np.load(p, allow_pickle=False)
            if previous["start"] != start or list(carry.shape) != previous["shape"]:
                raise ValueError("Carry origin/shape mismatch")
            accum[:, : carry.shape[1]] += carry
        for begin in range(0, len(xs), batch):
            columns = xs[begin : begin + batch]
            values = predict(top, columns)
            if (
                values.dtype != np.float32
                or values.shape != (len(columns), 6, side // 2, side // 2)
                or not np.isfinite(values).all()
            ):
                raise FloatingPointError("Invalid inference maps; no numerical fallback applied")
            for j, left in enumerate(columns):
                x0 = left // 2
                n = min(side // 2, wo - x0)
                w = weights[:length, :n]
                accum[:6, :, x0 : x0 + n] += values[j, :, :length, :n] * w[None]
                accum[6, :, x0 : x0 + n] += w
        ready = min(step // 2, ho - start)
        if not (accum[6, :ready] > 0).all():
            raise ValueError("Aggregation left uncovered output pixels")
        mean = np.ascontiguousarray(accum[:6, :ready] / accum[6:7, :ready])
        if not np.isfinite(mean).all():
            raise FloatingPointError("Nonfinite overlap-mean maps")
        band = save_array(folder / ("band_%05d.npy" % index), mean)
        band["start"] = start
        tail = accum[:, ready:]
        next_carry = None
        if tail.shape[1]:
            next_carry = save_array(folder / ("carry_%05d.npy" % index), tail)
            next_carry["start"] = start + ready
        state["bands"].append(band)
        state.update(
            next_strip=index + 1,
            carry=next_carry,
            tiles=state["tiles"] + len(xs),
            status="complete" if index + 1 == len(origins) else "partial",
        )
        dump(path, state)
        if previous and (not next_carry or previous["file"] != next_carry["file"]):
            (folder / previous["file"]).unlink(missing_ok=True)
        logger(
            "Completed tile-row %d/%d (%d tiles total)" % (index + 1, len(origins), state["tiles"]),
            flush=True,
        )
        if after_commit:
            after_commit(state)
    return state


def sigmoid(x):
    x = np.asarray(x, np.float64)
    return np.exp(-np.logaddexp(0, -x))


def rank_candidates(values, limit):
    # Columns: score,obj,vessel,fishing,size,offx,offy,output_row,output_col.
    if not len(values):
        return np.empty((0, 9), np.float64)
    order = np.lexsort((values[:, 8], values[:, 7], -values[:, 1], -values[:, 0]))
    return np.ascontiguousarray(values[order[:limit]])


def extract_candidates(folder, state, domain, limit=100000, chunk=256, logger=print):
    """NMS on global mean objectness, then global plateau lexicographic ties."""
    folder = Path(folder)
    reader = BandReader(folder, state)
    h, w = reader.height, reader.width
    pm = np.lib.format.open_memmap(
        folder / "local_maxima.npy", mode="w+", dtype=np.bool_, shape=(h, w)
    )
    for y in range(0, h, chunk):
        stop = min(y + chunk, h)
        a0, a1 = max(0, y - 1), min(h, stop + 1)
        obj = reader.read(a0, a1, 0)
        maximum = ndimage.maximum_filter(obj, size=3, mode="constant", cval=-np.inf)
        pm[y:stop] = obj[y - a0 : stop - a0] == maximum[y - a0 : stop - a0]
    pm.flush()
    components = np.lib.format.open_memmap(
        folder / "plateaus.npy", mode="w+", dtype=np.int32, shape=(h, w)
    )
    n = int(ndimage.label(pm, structure=np.ones((3, 3), bool), output=components))
    components.flush()
    seen = np.zeros(n + 1, bool)
    seen[0] = True
    kept = np.empty((0, 9), np.float64)
    eligible_count = 0
    for y in range(0, h, chunk):
        stop = min(y + chunk, h)
        ids, first = np.unique(np.asarray(components[y:stop]), return_index=True)
        new = ~seen[ids]
        seen[ids] = True
        first = first[new]
        if not len(first):
            continue
        yy, xx = first // w, first % w
        maps = reader.read(y, stop)
        v = maps[:, yy, xx].T.astype(np.float64)
        row = y + yy
        col = xx
        src_row = 2 * (row + v[:, 5])
        src_col = 2 * (col + v[:, 4])
        rr = np.floor(src_row + 0.5).astype(np.int64)
        cc = np.floor(src_col + 0.5).astype(np.int64)
        valid = (rr >= 0) & (rr < domain.shape[0]) & (cc >= 0) & (cc < domain.shape[1])
        inside = np.flatnonzero(valid)
        valid[inside] &= np.asarray(domain[rr[inside], cc[inside]], bool)
        v, row, col = v[valid], row[valid], col[valid]
        if len(v):
            if (v[:, 4:6] < -1e-6).any() or (v[:, 4:6] > 1 + 1e-6).any():
                raise ValueError("Offset map outside published clipped range")
            data = np.column_stack((sigmoid(v[:, 0]) * sigmoid(v[:, 1]), v, row, col))
            eligible_count += len(data)
            kept = rank_candidates(np.concatenate((kept, data)), limit)
        logger("Global NMS/ranking rows %d/%d" % (stop, h), flush=True)
    reader.close()
    pm._mmap.close()
    components._mmap.close()
    result = {
        "score": kept[:, 0],
        "objectness_logit": kept[:, 1].astype(np.float32),
        "vessel_logit": kept[:, 2].astype(np.float32),
        "fishing_logit": kept[:, 3].astype(np.float32),
        "length_log_pixels": kept[:, 4].astype(np.float32),
        "offset_x": kept[:, 5].astype(np.float32),
        "offset_y": kept[:, 6].astype(np.float32),
        "output_row": kept[:, 7].astype(np.int32),
        "output_col": kept[:, 8].astype(np.int32),
    }
    temp = folder / "candidates.partial.npz"
    np.savez_compressed(temp, **result)
    temp.replace(folder / "candidates.npz")
    info = {
        "eligible_global_plateau_peaks": eligible_count,
        "retained": len(kept),
        "limit": limit,
        "retention_truncated": eligible_count > len(kept),
        "plateau_components_total": n,
        "candidate_sha256": sha(folder / "candidates.npz"),
        "lowest_retained_score": float(kept[-1, 0]) if len(kept) else None,
    }
    dump(folder / "candidate_summary.json", info)
    return info
