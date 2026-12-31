"""Sentinel-1 vessel candidate detection using the complete CUDA ensemble."""

import argparse
import json
import re
import sys
import tempfile
import time
from pathlib import Path

from . import cuda, v2
from .v2 import check


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    doctor = commands.add_parser(
        "doctor", allow_abbrev=False, help="Check CUDA and run all twelve networks locally"
    )
    doctor.add_argument("--report", type=Path, help="New path for the diagnostic JSON")
    r = commands.add_parser(
        "run", allow_abbrev=False, help="Process a supported scene using the full ensemble"
    )
    for cmd in [doctor, r]:
        cmd.add_argument(
            "--models",
            type=Path,
            default=Path("models"),
            help="Root of the ten verified classifier files",
        )
    x = r.add_mutually_exclusive_group(required=True)
    x.add_argument("--archive", type=Path, help="Local xView3 .tar.gz")
    x.add_argument(
        "--links", type=Path, help="Private xView3 link list. Requires --scene-id and --online"
    )
    x.add_argument("--vv", type=Path, help="Calibrated VV GeoTIFF")
    x.add_argument(
        "--safe",
        type=Path,
        help="Experimental dual-polarization IW GRD SAFE folder or ZIP via SNAP",
    )
    r.add_argument("--gpt", default="gpt", help="SNAP Graph Processing Tool executable for --safe")
    r.add_argument("--vh", type=Path, help="Matching VH GeoTIFF")
    r.add_argument("--units", choices=["db", "power"], help="Units of both calibrated rasters")
    r.add_argument(
        "--scene-id", help="xView3 scene ID, automatically read from standard archive filenames"
    )
    r.add_argument("--product", help="Exact S1A/B IW GRDH 1SDV product ID")
    r.add_argument("--maps", type=Path, default=Path("maps"), help="Geographic source directory")
    r.add_argument("--rtc", type=Path, help="Local three-date RTC source directory")
    r.add_argument(
        "--online",
        action="store_true",
        help="Allow scene, map and RTC source requests. RTC requests can disclose approximate locations.",
    )
    r.add_argument("--output", type=Path, required=True, help="New output folder")
    return p


def validate(args):
    check(
        bool(args.vv) == bool(args.vh) == bool(args.units), "Supply --vv, --vh and --units together"
    )
    check(
        args.online or args.rtc,
        "Provide --rtc or authorize online map and history retrieval with --online",
    )
    check(
        not args.links or (args.online and args.scene_id),
        "--links requires --online and --scene-id",
    )
    if args.archive:
        match = re.search("[0-9a-f]{16}p", args.archive.name)
        check(
            not (match and args.scene_id and match[0] != args.scene_id),
            "Archive name and scene ID disagree",
        )
        check(match or args.scene_id or args.product, "Supply the scene ID or product name")
    if args.vv:
        check(
            args.product or args.scene_id,
            "Supply --product or --scene-id so the correct history can be found",
        )
    if args.scene_id:
        check(re.fullmatch("[0-9a-f]{16}p", args.scene_id), "Unexpected xView3 public ID")
    output = args.output.resolve()
    check(not output.exists(), "Output directory already exists. Choose a new folder.")
    check(
        not args.maps.resolve().is_relative_to(output),
        "Keep the map cache separate from the output",
    )
    return output


def run(args):
    start = time.perf_counter()
    if args.command == "doctor":
        info = cuda.preflight(args.models)
        cuda.exercise(args.models, info)
        if args.report:
            with args.report.open("x", encoding="utf8") as f:
                json.dump(info, f, indent=2, allow_nan=False)
        print("All 12 models ran on CUDA. Full-scene comparison is a separate check.")
        return
    output = validate(args)
    hardware = cuda.preflight(args.models)
    # Confirm that this GPU can run the convolution kernels before downloading a scene.
    probe, hardware["v2_max_error"] = v2.model()
    del probe
    from . import scene, ensemble, products
    import torch

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".sar-", dir=output.parent) as path:
        work = Path(path)
        dest = work / "result"
        dest.mkdir()
        if args.links:
            from .download import get

            args.archive = get(args.links, args.scene_id, work)
        if args.archive:
            check(args.archive.is_file(), "Missing local xView3 archive")
            archive_hash = v2.sha(args.archive)
        with scene.open_scene(args, work) as src:
            print(f"Scene {src.width} x {src.height}, EPSG {src.epsg}", flush=True)
            stats = dict(
                mode="V2 + CircleNet",
                device="cuda",
                hardware=hardware,
                source=src.source,
                grid=src.grid,
                geography="Model C",
                input_kind="xView3"
                if args.archive
                else "SAFE via SNAP"
                if args.safe
                else "calibrated GeoTIFF pair",
            )
            if args.archive:
                stats["archive_sha256"] = archive_hash
            result = ensemble.run_ensemble(src, args, dest, work, stats)
            torch.cuda.synchronize()
            stats["peak_gpu_bytes"] = torch.cuda.max_memory_allocated()
            products.export(dest, src, result, stats)
        stats.update(elapsed_seconds=time.perf_counter() - start, status="complete")
        (dest / "run.json").write_text(
            json.dumps(stats, indent=2, allow_nan=False, default=products.primitive) + "\n",
            encoding="utf8",
        )
        check(not output.exists(), "Output already exists")
        dest.rename(output)
    print(
        f"{stats['reports']:,} SAR candidates in {stats['elapsed_seconds']:.1f} s. Open",
        output / "map.html",
    )


def main():
    args = parser().parse_args()
    import subprocess, tarfile

    try:
        run(args)
    except (
        ValueError,
        RuntimeError,
        OSError,
        ImportError,
        FloatingPointError,
        tarfile.TarError,
        subprocess.CalledProcessError,
    ) as exc:
        print("Stopped:", exc, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Interrupted", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
