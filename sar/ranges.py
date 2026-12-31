"""Dynamic RTC range planner with verified compact GeoTIFF blocks."""

import base64
import hashlib
import json
import math
import os
import shutil
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib import error
from urllib import request as http

from . import acquire, rtc
from .frozen import require

ROOT = Path(__file__).resolve().parent
PREFIX = 32768
MAX = 4 * 1024**2

sha = lambda b: hashlib.sha256(b).hexdigest()
read = lambda p: json.loads(p.read_text(encoding="utf8"))
now = time.perf_counter


def write(p, data):
    t = p.with_name(p.name + ".new")
    t.write_bytes(data)
    t.replace(p)


def layout(raw, item, meta, xy):
    require(len(raw) == PREFIX and raw[:4] == b"II*\0", "Unrecognized TIFF header")
    pos = struct.unpack_from("<I", raw, 4)[0]
    n = struct.unpack_from("<H", raw, pos)[0]
    require(pos >= 8 and 0 < n <= 64, "First image directory")
    tags = {}
    for k in range(n):
        tag, kind, num, val = struct.unpack_from("<HHII", raw, pos + 2 + 12 * k)
        require(
            tag not in tags and kind in [1, 2, 3, 4, 5, 12] and num > 0, "Unsupported directory"
        )
        size = num * {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 12: 8}[kind]
        require(
            size <= 4 or (val + size <= PREFIX and val >= pos + 6 + 12 * n),
            "Directory outside header",
        )
        tags[tag] = (kind, num, val)
    h, w = item["props"]["proj:shape"]
    nw = (w + 511) // 512
    nt = nw * ((h + 511) // 512)
    for tag, v in [
        (256, w),
        (257, h),
        (258, 32),
        (259, 8),
        (277, 1),
        (317, 3),
        (322, 512),
        (323, 512),
        (339, 3),
    ]:
        require(tags[tag][1:] == (1, v), "Unexpected TIFF layout")
    require(tags[324][:2] == tags[325][:2] == (4, nt), "Tile arrays")
    a, b = tags[324][2], tags[325][2]
    require(abs(a - b) >= nt * 4 and 330 not in tags, "Invalid tile index")
    offsets = struct.unpack_from("<%dI" % nt, raw, a)
    lengths = struct.unpack_from("<%dI" % nt, raw, b)
    tasks = rtc.requests(item, xy, 26 if meta["lag_days"] else 40)
    ids = sorted((r // 512) * nw + c // 512 for r, c in tasks)
    pieces = sorted((offsets[i], offsets[i] + lengths[i], i) for i in ids)
    require(
        all(PREFIX <= u < v <= meta["bytes"] and v - u <= MAX for u, v, _ in pieces),
        "Missing or invalid block",
    )
    groups = []
    packed = bytearray(raw)
    # The compact cache has no overview chain or COG-specific block leader/trailer contract.
    packed[8:pos] = bytes(pos - 8)
    struct.pack_into("<I", packed, pos + 2 + 12 * n, 0)
    packed[a : a + nt * 4] = bytes(nt * 4)
    packed[b : b + nt * 4] = bytes(nt * 4)
    out = PREFIX
    for lo, hi, i in pieces:
        require(not groups or groups[-1][1] <= lo, "Overlapping blocks")
        if not groups or lo - groups[-1][1] > 8 or hi - groups[-1][0] > MAX:
            groups.append([lo, hi, []])
        group = groups[-1]
        group[1] = hi
        group[2].append((lo, hi, i, out))
        struct.pack_into("<I", packed, a + 4 * i, out)
        struct.pack_into("<I", packed, b + 4 * i, hi - lo)
        out += hi - lo
    return bytes(packed), groups


def validate(m, lo, end, res, body):
    require(
        res.status == 206 and res.headers.get("ETag") == m["etag"], "Unexpected version or response"
    )
    require(
        res.headers.get("Content-Range") == "bytes %d-%d/%d" % (lo, end - 1, m["bytes"])
        and len(body) == end - lo,
        "Invalid range",
    )
    require(
        res.headers.get("Content-MD5") == base64.b64encode(hashlib.md5(body).digest()).decode(),
        "Transaction digest mismatch",
    )
    return body


class Remote:
    def __init__(self):
        self.api = acquire.PublicFile()
        self.lock = threading.Lock()
        self.attempts = self.payload = self.calls = 0

    def __call__(self, m, lo, end):
        require(
            m["url"].startswith(acquire.BASE) and 0 <= lo < end <= m["bytes"] and end - lo <= MAX,
            "Invalid range",
        )
        stale = None
        for j in range(6):
            key = None
            try:
                key = self.api.key(stale)
                headers = {
                    "Range": "bytes=%d-%d" % (lo, end - 1),
                    "If-Match": m["etag"],
                    "x-ms-range-get-content-md5": "true",
                    "Accept-Encoding": "identity",
                }
                with self.lock:
                    self.attempts += 1
                with self.api.access.open(
                    http.Request(m["url"] + "?" + key, headers=headers), timeout=75
                ) as r:
                    body = r.read(end - lo + 1)
                    with self.lock:
                        self.payload += len(body)
                    validate(m, lo, end, r, body)
                    with self.lock:
                        self.calls += 1
                    return body
            except Exception as exc:
                code = getattr(exc, "code", None)
                reason = "HTTP " + str(code) if code else type(exc).__name__
                if isinstance(exc, error.HTTPError):
                    exc.close()
                if code in [401, 403]:
                    stale = key
                if code in [400, 404, 412, 416] or j == 5:
                    break
                time.sleep(min(2**j, 12))
        raise RuntimeError(
            "RTC range unavailable (" + reason + "). Check the source, then retry."
        ) from None


def describe(meta, groups):
    return dict(
        product=meta["product"],
        band=meta["band"],
        lag=meta["lag_days"],
        full_bytes=meta["bytes"],
        requests=len(groups),
        tiles=sum(len(g[2]) for g in groups),
        payload=sum(hi - lo for _, _, s in groups for lo, hi, i, o in s),
        range_bytes=sum(end - lo for lo, end, s in groups),
    )


def stage(root, xy, get, jobs, record, spec, reserve=8 * 2**30):
    start = now()
    plan, items, layers = spec
    root.mkdir(exist_ok=True, parents=True)
    require(1 <= jobs <= 16, "Concurrent range limit")

    def one(job):
        i, lo, end = job
        m = plan[i]
        p = root / ("%d_%010d_%010d.part" % (i, lo, end))
        mark = p.with_suffix(".sha256")
        if (
            p.is_file()
            and mark.is_file()
            and p.stat().st_size == end - lo
            and mark.read_bytes() == sha(p.read_bytes()).encode()
        ):
            return p, True
        data = get(m, lo, end)
        require(len(data) == end - lo, "Incomplete transfer")
        write(p, data)
        write(mark, sha(data).encode())
        return p, False

    with ThreadPoolExecutor(jobs) as pool:
        headers = list(pool.map(one, [(i, 0, PREFIX) for i in range(len(plan))]))
        record["prefix_sha256"] = [sha(p.read_bytes()) for p, _ in headers]
        layouts = [
            layout(h[0].read_bytes(), items[m["product"]], m, xy) for m, h in zip(plan, headers)
        ]
        tasks = [(i, lo, end) for i, (_, gs) in enumerate(layouts) for lo, end, _ in gs]
        recs = [describe(m, g) for m, (_, g) in zip(plan, layouts)]
        record.update(
            files=recs,
            workers=jobs,
            header_bytes=len(plan) * PREFIX,
            blocks=sum(x["tiles"] for x in recs),
            payload_bytes=sum(x["payload"] for x in recs),
            requested_bytes=sum(x["range_bytes"] for x in recs) + len(plan) * PREFIX,
            endpoints=len(plan) + len(tasks),
            plan_s=now() - start,
        )
        print(
            "Planned",
            record["blocks"],
            "tiles in",
            len(tasks),
            "ranges,",
            record["requested_bytes"],
            "bytes",
            flush=True,
        )
        record["reused_bytes"] = sum(PREFIX for _, cached in headers if cached)
        require(record["blocks"] > 0, "Empty RTC range plan")
        require(
            shutil.disk_usage(root).free > 2 * record["requested_bytes"] + reserve,
            "Need more free space for planned RTC data",
        )
        queue = {pool.submit(one, t): t for t in tasks}
        try:
            for j, job in enumerate(as_completed(queue), 1):
                p, cached = job.result()
                if cached:
                    record["reused_bytes"] += p.stat().st_size
                if j % 100 == 0 or j == len(tasks):
                    print(
                        "Ranges",
                        j,
                        "/",
                        len(tasks),
                        "after",
                        round(now() - start, 2),
                        "s",
                        flush=True,
                    )
        except BaseException:
            for f in queue:
                f.cancel()
            raise
    record.update(transfer_s=now() - start)
    if isinstance(get, Remote):
        record.update(
            http_attempts=get.attempts,
            successful_requests=get.calls,
            received_response_bytes=get.payload,
        )
    return layouts, layers


def part(root, i, lo, end):
    return root / ("%d_%010d_%010d.part" % (i, lo, end))


def pack(root, dest, layouts, record, spec):
    """Copy requested compressed tiles directly. Do not interpolate or recompress."""
    start = now()
    plan, items, layers = spec

    record["compact"] = []
    for i, (m, (header, groups)) in enumerate(zip(plan, layouts)):
        item = items[m["product"]]
        output = rtc.image_path(dest, item, m["band"])
        output.parent.mkdir(exist_ok=True, parents=True)
        tmp = output.with_suffix(".building")
        h = hashlib.sha256()
        with tmp.open("wb") as f:
            f.write(header)
            h.update(header)
            for lo, end, pieces in groups:
                path = part(root, i, lo, end)
                buf = path.read_bytes()
                require(
                    len(buf) == end - lo
                    and path.with_suffix(".sha256").read_bytes() == sha(buf).encode(),
                    "Range changed on disk",
                )
                for a, b, j, offset in pieces:
                    require(offset == f.tell(), "Tile indexing mismatch")
                    data = memoryview(buf)[a - lo : b - lo]
                    f.write(data)
                    h.update(data)
            f.flush()
            os.fsync(f.fileno())
        tmp.replace(output)
        # Check the projected grid and every rewritten TIFF offset and size.
        with rtc.open_file(item, m["band"], dest) as ds:
            w = math.ceil(ds.width / 512)
            for _, _, pieces in groups:
                for a, b, j, offset in pieces:
                    k = "%d_%d" % (j % w, j // w)
                    require(
                        int(ds.get_tag_item("BLOCK_SIZE_" + k, "TIFF", bidx=1)) == b - a
                        and int(ds.get_tag_item("BLOCK_OFFSET_" + k, "TIFF", bidx=1)) == offset,
                        "Unexpected compact block",
                    )
        rec = dict(file=m["relative_path"], size=output.stat().st_size, sha256=h.hexdigest())
        require(rec["size"] == PREFIX + record["files"][i]["payload"], "Unexpected compact size")
        record["compact"].append(rec)
    record["compact_bytes"] = sum(x["size"] for x in record["compact"])
    record["packing_s"] = now() - start
    return layers


def namespace(cache, spec):
    # A file index is meaningful only inside a versioned, ordered source set.
    ident = sha(json.dumps(spec[0], sort_keys=True, separators=(",", ":")).encode())
    return Path(cache) / ident[:32]
