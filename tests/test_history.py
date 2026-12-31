"""Independent indexing and registration controls. Local, synthetic, no network."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import rasterio as rio
from rasterio.transform import from_origin

from sar import circle, history, native, rtc, temporal


class History(unittest.TestCase):
    def test_samples_and_registration(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            rows = np.array([[200, 210], [505, 511], [698, 705], [907, 903]])
            xy = np.column_stack([300005 + 10 * rows[:, 1], 4999995 - 10 * rows[:, 0]])
            grid = dict(height=1024, width=1024, epsg=32633, geotransform=[3e5, 10, 0, 5e6, 0, -10])
            names = {
                str(d): [
                    f"S1B_IW_GRDH_1SDV_202004{25 - d:02d}T051836_202004{25 - d:02d}T051901_{20946 - 175 * (d // 12):06d}_027BB4_AAAA"
                ]
                for d in (0, 12, 24)
            }
            (root / "products.json").write_text(json.dumps(names))
            data = (
                np.random.default_rng(107).uniform(0.0001, 0.2, size=(2, 1024, 1024)).astype("f4")
            )
            for d, group in names.items():
                for i, b in enumerate(("vv", "vh")):
                    if i == 0 and d != "0":
                        continue
                    path = rtc.image_path(root, dict(product=group[0]), b)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with rio.open(
                        path,
                        "w",
                        driver="GTiff",
                        width=1024,
                        height=1024,
                        transform=from_origin(3e5, 5e6, 10, 10),
                        crs="EPSG:32633",
                        dtype="float32",
                        count=1,
                        tiled=True,
                        blockxsize=512,
                        blockysize=512,
                        nodata=-32768,
                    ) as ds:
                        ds.write(data[i], 1)
            layers = temporal.local_layers(grid, names["0"][0], root)
            args = SimpleNamespace(online=False, rtc=root)
            cubes = temporal.sample(layers, None, np.vstack([xy, xy]), args, None, {})
            for i, (r, c) in enumerate(rows):
                np.testing.assert_array_equal(
                    cubes[2][0][i], data[:, r - 40 : r + 41, c - 40 : c + 41]
                )
                np.testing.assert_array_equal(
                    cubes[0][0][i, 0], data[1, r - 26 : r + 27, c - 26 : c + 27]
                )
            raw = history.powerdb(cubes[2][0][:4]).astype("f4")
            values, offsets, diag = history.estimate(rows, rows, raw, cubes)
            self.assertEqual(diag["registration"]["clear"], 4)
            self.assertTrue(np.isfinite(values).all())
            self.assertTrue((offsets == 0).all())
            cubes[0][0][0, 0] = np.nan
            cubes[0][1][0, 0] = -1
            with self.assertRaisesRegex(ValueError, "Missing nominal"):
                history.estimate(rows, rows, raw, cubes)

    def test_circle_overlap(self):
        with tempfile.TemporaryDirectory() as wd:
            rng = np.random.default_rng(132)
            true = rng.normal(size=(6, 60, 60)).astype("f4")
            true[4:] = 0.5

            def predict(top, cols):
                return np.array(
                    [true[:, top // 2 : top // 2 + 16, x // 2 : x // 2 + 16] for x in cols]
                )

            quiet = lambda *args, **kwargs: None
            state = circle.aggregate(
                wd, "unit", 80, 80, predict, side=32, step=20, batch=2, logger=quiet
            )
            reader = circle.BandReader(wd, state)
            np.testing.assert_allclose(reader.read(0, 40), true[:, :40, :40], atol=1e-6)
            reader.close()
            info = circle.extract_candidates(
                wd, state, np.ones((80, 80), bool), limit=12, logger=quiet
            )
            self.assertEqual(info["retained"], 12)

    def test_classifier_chip(self):
        raw = np.random.default_rng(93).normal(-18, 3, (2, 480, 520)).astype("f4")
        chips, cores, stats = native.extract(raw, np.array([[200, 326]], int))
        np.testing.assert_array_equal(cores[0], raw[:, 160:241, 286:367])
        self.assertEqual(chips.shape, (1, 2, 224, 224))
        self.assertEqual(chips.dtype, np.uint8)


if __name__ == "__main__":
    unittest.main()
