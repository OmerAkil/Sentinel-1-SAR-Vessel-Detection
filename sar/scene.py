"""Local, streaming inputs for Sentinel-1 calibrated radar intensity."""

import re
import shutil
import subprocess
import tarfile
from contextlib import ExitStack, contextmanager
from pathlib import Path, PurePosixPath

import numpy as np
import rasterio as rio
from rasterio.windows import Window

from .v2 import ASSETS, check


def utm(epsg):
    return epsg is not None and epsg // 100 in (326, 327) and 1 <= epsg % 100 <= 60


def archive_pair(archive, work):
    """Only copy the two expected file streams to fixed names inside scratch."""
    check(archive.is_file(), "Missing xView3 tar.gz")
    names = ["VV_dB.tif", "VH_dB.tif"]
    seen = {}
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            name = PurePosixPath(member.name).name
            if name not in names:
                continue
            check(
                member.isfile() and name not in seen and 0 < member.size <= 12 * 2**30,
                "Invalid or duplicate TIFF in archive",
            )
            check(
                shutil.disk_usage(work).free > member.size + 2**28,
                "Insufficient space to extract the two TIFFs",
            )
            with tar.extractfile(member) as src, (work / name).open("xb") as out:
                shutil.copyfileobj(src, out, 2**20)
            check((work / name).stat().st_size == member.size, "Truncated archive")
            seen[name] = PurePosixPath(member.name).parent
    check(
        len(seen) == 2 and len(set(seen.values())) == 1,
        "Expected one pair of VV_dB.tif and VH_dB.tif in the same folder",
    )
    return tuple(work / n for n in names)


def snap_pair(safe, gpt, work):
    if safe.is_dir():
        safe = safe / "manifest.safe"
    check(
        safe.is_file() and (safe.name.lower() == "manifest.safe" or safe.suffix.lower() == ".zip"),
        "Expected a Sentinel-1 IW GRD SAFE folder or ZIP",
    )
    exe = shutil.which(str(gpt))
    check(
        exe,
        "Install ESA SNAP with Microwave Toolbox and pass --gpt with the path to its gpt executable",
    )
    print(
        "Preprocessing with SNAP. The first use may require orbit and elevation downloads.",
        flush=True,
    )
    subprocess.run(
        [
            exe,
            str(ASSETS / "grd.xml"),
            "-Psource=" + str(safe.resolve()),
            "-Pdest=" + str(work.resolve()),
        ],
        check=True,
    )
    return tuple(work / f"Sigma0_{p}.tif" for p in ("VV", "VH"))


class Scene:
    def __init__(self, datasets, units):
        self.units = units
        a, b = datasets
        check(
            units in ("db", "power"),
            "Specify --units db for dB or --units power for linear backscatter",
        )
        for ds, pol in zip(datasets, ("VV", "VH")):
            check(
                ds.driver == "GTiff"
                and ds.count == 1
                and ds.crs
                and ds.dtypes[0] in ("float32", "float64"),
                "Provide one calibrated floating-point, georeferenced GeoTIFF per band",
            )
            check(
                ds.scales[0] == 1 and ds.offsets[0] == 0, "Apply scale and offset before processing"
            )
            d = (ds.descriptions[0] or "").lower()
            check(
                not (
                    "linear_power" in d
                    and units != "power"
                    or re.search(r"(^|[ _])db($|[ _])", d)
                    and units != "db"
                ),
                "Band units disagree with --units",
            )
            wrong = "VH" if pol == "VV" else "VV"
            for tag in [d, Path(ds.name).stem]:
                tag = tag.upper()
                check(
                    not (
                        re.search("(^|[^A-Z])" + wrong + "([^A-Z]|$)", tag)
                        and not re.search("(^|[^A-Z])" + pol + "([^A-Z]|$)", tag)
                    ),
                    f"Expected {pol}. The filename or band label indicates {wrong}.",
                )
        check(
            a.crs == b.crs
            and a.shape == b.shape
            and a.transform.almost_equals(b.transform, precision=1e-7),
            "VV/VH grids differ. Co-register the bands first.",
        )
        self.source = dict(
            shape=list(a.shape), transform=list(a.transform)[:6], crs=str(a.crs), units=units
        )
        target = a.crs
        t = a.transform
        check(t.a > 0 and t.e < 0 and t.b == 0 and t.d == 0, "Expected north-up axes")
        native = utm(target.to_epsg()) and abs(t.a - 10) < 1e-7 and abs(t.e + 10) < 1e-7
        check(native, "The ensemble requires the native north-up 10 m UTM grid")
        self.data = datasets
        # Reject swapped radiometric units before a potentially long scan.
        if units == "db":
            for ds in datasets:
                sample = ds.read(
                    1, out_shape=(min(ds.height, 256), min(ds.width, 256)), masked=True
                ).compressed()
                sample = sample[np.isfinite(sample) & (sample != -32768)]
                if len(sample) > 64:
                    check(
                        np.median(sample) < 0,
                        "The dB channel looks like power or unmasked zero padding. Check --units and NoData.",
                    )
        self.resampled = not native
        self.epsg = target.to_epsg()
        self.height, self.width = datasets[0].shape
        self.transform = datasets[0].transform
        check(
            self.width <= 60000 and self.height <= 60000 and min(self.width, self.height) > 100,
            "Expected 101 to 60,000 pixels per side",
        )
        self.grid = dict(
            epsg=self.epsg,
            height=self.height,
            width=self.width,
            geotransform=list(self.transform.to_gdal()),
        )

    def read(self, top, bottom, left, right):
        out = np.empty((2, bottom - top, right - left), "f4")
        for i, band in enumerate(self.data):
            x = band.read(
                1,
                window=Window(left, top, right - left, bottom - top),
                out_dtype="float32",
                masked=True,
            )
            plane = x.filled(-32768.0)
            plane[~np.isfinite(plane)] = -32768
            if self.units == "power":
                good = plane > 0
                np.log10(plane, out=plane, where=good)
                np.multiply(plane, 10, out=plane, where=good)
                plane[~good] = -32768
            out[i] = plane
        return out


@contextmanager
def open_scene(args, work):
    with ExitStack() as stack:
        stack.enter_context(
            rio.Env(GDAL_CACHEMAX=192 * 2**20, GDAL_PAM_ENABLED="NO", GDAL_NUM_THREADS="1")
        )
        if args.archive:
            pair = archive_pair(args.archive, work)
            units = "db"
        elif args.safe:
            pair = snap_pair(args.safe, args.gpt, work)
            units = "power"
        else:
            pair = (args.vv, args.vh)
            units = args.units
        check(all(f and f.is_file() for f in pair), "Both VV and VH GeoTIFFs must exist locally")
        check(not pair[0].samefile(pair[1]), "VV and VH must be different files")
        datasets = [stack.enter_context(rio.open(p, driver="GTiff")) for p in pair]
        yield Scene(datasets, units)
