"""One full SAR pipeline. Every neural model runs on CUDA."""

import hashlib
import shutil
import time
import numpy as np

from . import cuda, engine, frozen, geo, native, products, temporal, v2
from .v2 import check


def positions(row, col):
    return hashlib.sha256(np.column_stack([row, col]).astype("<i4").tobytes()).hexdigest()


def results(a, out):
    selected = []
    for i in np.flatnonzero(out["retained"]):
        vr = int(out["v2_rank"][i])
        votes = out["votes"][i]
        selected.append(
            dict(
                site=str(out["site"][i]),
                row=float(out["row"][i]),
                col=float(out["col"][i]),
                route=str(out["route"][i]),
                v2_rank=vr or None,
                circle_rank=int(out["circle_rank"][i]) or None,
                v2_logit=float(a["vscore"][vr - 1]) if vr else None,
                votes=int(votes) if votes != "" else None,
                decision=str(out["radar_decision"][i]),
            )
        )
    return selected


def run_ensemble(src, args, dest, work, stats):
    sid, layers, record = temporal.discover(src.grid, args)
    stats["scene_id"] = sid
    stats["rtc_products"] = {
        str(k): [item["product"] for item in group] for k, group in layers.items()
    }
    from .classify import score

    h, w = src.height, src.width
    check(
        shutil.disk_usage(work).free > h * w * 19 + 2**30,
        "Insufficient free space for full scene and intermediate maps",
    )
    domain = np.memmap(work / "domain.bin", dtype="?", mode="w+", shape=(h, w))
    raw = np.memmap(work / "pair.bin", dtype="f4", mode="w+", shape=(2, h, w))
    try:
        domain[:] = False
        print("V2 on CUDA", flush=True)
        start = time.perf_counter()
        bank, info = v2.scan(src, domain)
        stats["v2_seconds"] = time.perf_counter() - start
        digest = hashlib.sha256()
        for i in range(0, h, 256):
            digest.update(np.packbits(domain[i : i + 256], axis=1).tobytes())
        stats["domain_sha256"] = digest.hexdigest()
        stats["v2_positions_sha256"] = positions(bank["row"], bank["col"])
        stats.update(info)
        meta = engine.descriptor(sid, src.grid, info["eligible_centres"])
        check(meta["depth"] >= 3, "Insufficient support for registration")
        if info["bank_truncated"]:
            check(bank["logit"][-1] < v2.CUTOFF, "V2 bank truncated above cutoff")
        v = dict(rc=np.column_stack([bank["row"], bank["col"]]), score=bank["logit"])
        for i in range(0, h, 256):
            raw[:, i : i + 256] = src.read(i, min(h, i + 256), 0, w)
        raw.flush()
        domain.flush()
        print("CircleNet on CUDA", flush=True)
        start = time.perf_counter()
        c, stats["circle"] = cuda.circle_bank(raw, domain, work, args.models)
        stats["circle_seconds"] = time.perf_counter() - start
        stats["circle_positions_sha256"] = positions(c["output_row"], c["output_col"])
        a = engine.banks(v, c)
        tags, tiles = geo.classify(src.grid, {"v": a["vxy"], "c": a["cxy"]}, args.maps, args.online)
        a.update(tags)
        stats.update(engine.shortlist(meta, a, tiles))
        vpos, cpos = engine.sites(a)
        points = np.vstack([vpos, cpos])
        x0, _, _, y0, _, _ = src.grid["geotransform"]
        xy = np.column_stack([x0 + 10 * (points[:, 1] + 0.5), y0 - 10 * (points[:, 0] + 0.5)])
        cubes = temporal.sample(layers, record, xy, args, work, stats)
        core = np.stack([raw[:, r - 40 : r + 41, c - 40 : c + 41] for r, c in vpos])
        out, local, offsets = engine.finish(meta, a, stats, core, cubes)
        del cubes, core
        np.savez_compressed(dest / "registration.npz", rc=points, offsets=offsets, local=local)
        mask = frozen.singles(out)
        loc = np.column_stack([out["row"], out["col"]])[mask]
        if len(loc):
            chips, windows, stats["stretch"] = native.extract(raw, loc)
            print("Ten classifiers on CUDA", flush=True)
            start = time.perf_counter()
            scores = score(chips, args.models / "P89_tumen")
            stats["classifier_seconds"] = time.perf_counter() - start
        else:
            windows = np.empty((0, 2, 81, 81), "f4")
            scores = np.empty((0, 10), "f4")
        out["chip_sha256"] = np.full(len(mask), "", dtype="U64")
        if len(loc):
            out["chip_sha256"][mask] = [hashlib.sha256(x.tobytes()).hexdigest() for x in chips]
        frozen.filter_reports(out, scores, windows)
        products.table(dest / "proposals.csv", out)
        products.table(
            dest / "votes.csv",
            dict(site=out["site"][mask], **{f"fold_{i}": v for i, v in enumerate(scores.T)}),
        )
        stats["after_type"] = int(out["after_type"].sum())
        return results(a, out)
    finally:
        domain._mmap.close()
        raw._mmap.close()
