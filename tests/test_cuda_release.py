"""Local contract tests. Test doubles only in tests, never a runtime inference option."""

import csv
import json
import tarfile
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import rasterio as rio
from scipy.ndimage import minimum_filter
from sar import cuda, ensemble, scene, v2, geo, temporal, classify, rtc
from sar.__main__ import parser, run, validate


class Release(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.root = Path(tmp.name)
        self.addCleanup(tmp.cleanup)
        self.names = {
            str(d): [
                f"S1B_IW_GRDH_1SDV_202004{25 - d:02d}T051836_202004{25 - d:02d}T051901_{20946 - 175 * (d // 12):06d}_027BB4_AAAA"
            ]
            for d in (0, 12, 24)
        }

    def args(self, *ops):
        return parser().parse_args(["run", *ops, "--output", str(self.root / "out")])

    def test_no_cuda(self):
        with self.assertRaisesRegex(ValueError, "NVIDIA GPU"):
            cuda.require_cuda(SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)))

    def test_no_download_before_gpu_check(self):
        args = self.args(
            "--links", "unavailable.txt", "--online", "--scene-id", "028df92a2e68b7bap"
        )
        with (
            patch("sar.cuda.preflight", side_effect=ValueError("No device")),
            patch("sar.download.get") as get,
        ):
            with self.assertRaisesRegex(ValueError, "No device"):
                run(args)
            get.assert_not_called()
            self.assertFalse(args.output.exists())

    def test_no_single_model_fallback(self):
        with self.assertRaisesRegex(ValueError, "Missing 10 required"):
            cuda.verify_models(self.root)
        self.assertEqual(len(cuda.classifier_files()), 10)
        self.assertEqual(v2.sha(v2.ASSETS / "model_weights.npz"), v2.WEIGHT_HASH)
        opts = parser().format_help()
        for bad in ("--device", "--mode", "--cutoff", "--resample"):
            self.assertNotIn(bad, opts)
            self.assertNotIn(
                bad, parser()._subparsers._group_actions[0].choices["run"]._option_string_actions
            )

    def test_history_required(self):
        with self.assertRaisesRegex(ValueError, "--rtc"):
            validate(self.args("--archive", "028df92a2e68b7bap.tar.gz"))

    def test_archive_identity(self):
        with self.assertRaisesRegex(ValueError, "disagree"):
            validate(
                self.args(
                    "--archive",
                    "028df92a2e68b7bap.tar.gz",
                    "--scene-id",
                    "0000000000000000p",
                    "--online",
                )
            )

    def test_duplicate_band(self):
        src = self.root / "vv"
        src.write_bytes(b"dummy")
        archive = self.root / "wrong.tar.gz"
        with tarfile.open(archive, "w:gz") as f:
            for _ in range(2):
                f.add(src, arcname="t/VV_dB.tif")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            scene.archive_pair(archive, self.root)

    def test_maps_required(self):
        with self.assertRaisesRegex(ValueError, "Missing map"):
            geo.file_for(self.root, "gshhg.zip", False)

    def test_existing_results(self):
        path = self.root / "out"
        path.mkdir()
        with self.assertRaisesRegex(ValueError, "exists"):
            validate(self.args("--archive", "028df92a2e68b7bap.tar.gz", "--online"))

    def test_catalogue_records(self):
        records = json.loads((temporal.ROOT / "catalog_snapshots.json").read_bytes())
        self.assertEqual(len(records), 13)
        for sid, rec in records.items():
            t = rec["rows"]["0"][0]["props"]
            grid = dict(
                epsg=t["proj:epsg"],
                geotransform=[t["proj:transform"][2], 10, 0, t["proj:transform"][5], 0, -10],
                height=t["proj:shape"][0],
                width=t["proj:shape"][1],
            )
            _, layers, _ = temporal.discover(
                grid,
                SimpleNamespace(
                    scene_id=sid, product=None, archive=None, safe=None, rtc=None, online=False
                ),
            )
            self.assertEqual(
                [x["product"] for x in temporal.source.plan(layers, lambda url: (0, ""))[0]],
                [x["product"] for x in rec["checks"]],
            )

    def test_strip_boundaries(self):
        rng = np.random.default_rng(42)
        a = rng.normal(-18, 2, size=(2, 622, 777)).astype("f4")
        a[:, 255:269, 415:419] = -32768
        src = SimpleNamespace(height=622, width=777, read=lambda t, b, l, r: a[:, t:b, l:r])
        dom = np.zeros(a.shape[1:], bool)
        with patch("sar.v2.model", return_value=(lambda z: z[0], 0.0)):
            bank, _ = v2.scan(src, dom)
        good = (a != -32768).all(0)
        expected = minimum_filter(good, size=101, mode="constant", cval=0)
        np.testing.assert_array_equal(dom, expected)
        score = v2.normalize(a, good)[0]
        score[~dom] = -np.inf
        peaks = np.column_stack(np.nonzero(v2.maxima(np.pad(score, 5, constant_values=-np.inf), 5)))
        np.testing.assert_array_equal(peaks, np.array(sorted(zip(bank["row"], bank["col"]))))

    def raster(self, path, data, res=10):
        path.parent.mkdir(parents=True, exist_ok=True)
        with rio.open(
            path,
            "w",
            driver="GTiff",
            crs="EPSG:32633",
            width=data.shape[1],
            height=data.shape[0],
            count=1,
            dtype="float32",
            transform=rio.transform.from_origin(300000, 5000000, res, res),
            tiled=True,
            blockxsize=512,
            blockysize=512,
            nodata=-32768,
        ) as f:
            f.write(data, 1)

    def test_reject_20m(self):
        for name in ["VV", "VH"]:
            self.raster(self.root / (name + ".tif"), np.full((640, 640), -20, "f4"), res=20)
        args = self.args(
            "--vv",
            str(self.root / "VV.tif"),
            "--vh",
            str(self.root / "VH.tif"),
            "--units",
            "db",
            "--product",
            self.names["0"][0],
            "--online",
        )
        with self.assertRaisesRegex(ValueError, "10 m UTM"):
            with scene.open_scene(args, self.root):
                pass

    def test_local_integration_with_test_doubles(self):
        # Exercise raster IO, the ordinary registration, pairing, filtering and GIS export.
        # Synthetic model outputs and a synthetic ocean mask give no performance evidence.
        rng = np.random.default_rng(135)
        db = rng.normal(-20, 1, (2, 1024, 1024)).astype("f4")
        coords = [
            (174, 154),
            (248, 450),
            (320, 770),
            (470, 227),
            (615, 516),
            (644, 840),
            (734, 200),
            (837, 631),
        ]
        for i, (r, c) in enumerate(coords):
            db[:, r, c] = 20 - i
        for i, name in enumerate(("VV", "VH")):
            self.raster(self.root / (name + "_dB.tif"), db[i])
        archive = self.root / "new.tar.gz"
        with tarfile.open(archive, "w:gz") as f:
            for p in self.root.glob("*_dB.tif"):
                f.add(p, arcname="new/" + p.name)
        hist = self.root / "history"
        hist.mkdir()
        (hist / "products.json").write_text(json.dumps(self.names))
        for d, group in self.names.items():
            for b in ["vv", "vh"] if d == "0" else ["vh"]:
                a = db[int(b == "vh")] if d == "0" else rng.normal(-22, 1, (1024, 1024))
                self.raster(
                    rtc.image_path(hist, dict(product=group[0]), b),
                    np.power(10.0, a / 10).astype("f4"),
                )

        def circle(raw, domain, work, root):
            from scipy.special import expit

            ij = np.asarray([coords[k] for k in [0, 1, 2, 5, 6, 7]]) // 2
            z = np.arange(8, 2, -1, dtype=float)
            return dict(
                output_row=ij[:, 0],
                output_col=ij[:, 1],
                offset_y=z * 0,
                offset_x=z * 0,
                score=expit(z) ** 2,
                objectness_logit=z,
                vessel_logit=z,
            ), dict(tiles=4)

        def water(grid, banks, *args):
            flags = dict(state=np.ones((205, 205), np.uint8))
            for k, ij in banks.items():
                flags[k + "water"] = flags[k + "missing"] = np.zeros(len(ij), bool)
            return flags, []

        args = self.args(
            "--archive", str(archive), "--product", self.names["0"][0], "--rtc", str(hist)
        )
        with (
            patch.object(v2, "model", return_value=(lambda z: z[0], 0.0)),
            patch.object(cuda, "circle_bank", side_effect=circle),
            patch.object(geo, "classify", side_effect=water),
            patch.object(
                classify, "score", side_effect=lambda chips, folder: np.ones((len(chips), 10), "f4")
            ) as scoring,
        ):
            with tempfile.TemporaryDirectory(dir=self.root) as wd:
                work = Path(wd)
                dest = work / "out"
                dest.mkdir()
                with scene.open_scene(args, work) as src:
                    info = dict(mode="test doubles", geography="synthetic")
                    reports = ensemble.run_ensemble(src, args, dest, work, info)
                    from sar import products

                    products.export(dest, src, reports, info)
                self.assertEqual(info["proposals"], 7)
                self.assertEqual(info["eligible_centres"], 924**2)
                self.assertEqual(info["registration"]["clear"], 5)
                self.assertGreater(len(reports), 0)
                self.assertTrue(scoring.called)
                with (dest / "inventory.csv").open(newline="") as f:
                    rows = list(csv.DictReader(f))
                features = json.loads((dest / "reports.geojson").read_bytes())["features"]
                self.assertEqual([r["site"] for r in rows], [f["id"] for f in features])
                self.assertIn(
                    "data:image/png;base64,", (dest / "map.html").read_text(encoding="utf8")
                )
                for name, h in info["output_sha256"].items():
                    self.assertEqual(v2.sha(dest / name), h)
