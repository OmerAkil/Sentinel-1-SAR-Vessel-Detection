import hashlib
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

from sar import weights
from tools import fetch_classifiers as download
from tools import install

ROOT = Path(__file__).resolve().parents[1]


class Distribution(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.directory = Path(tmp.name)
        self.addCleanup(tmp.cleanup)

    def test_water_coverage(self):
        from sar.geo import SOURCES, tile

        names = {tile(lon, lat) for lon in range(-180, 180, 10) for lat in range(-50, 90, 10)}
        self.assertEqual(len(names), 504)
        self.assertEqual(set(SOURCES), names | {"gshhg.zip", "ports.geojson"})
        for name in names:
            tile_spec = SOURCES[name]
            self.assertEqual(
                tile_spec["url"],
                "https://storage.googleapis.com/global-surface-water/downloads/extent/" + name,
            )
            self.assertGreater(tile_spec["bytes"], 0)
            self.assertRegex(tile_spec["sha256"], r"^[0-9a-f]{64}$")

    def test_reference(self):
        control = json.loads((ROOT / "benchmark/control.json").read_bytes())
        data = json.loads((ROOT / "benchmark/reference_gpu.json").read_bytes())
        self.assertEqual(len(control), 18)
        self.assertEqual(data["comparison"]["observed"], control)
        self.assertEqual(data["hardware"]["models_exercised"], 12)
        self.assertEqual(len(download.FILES), 10)

    def test_clean_install_evidence(self):
        from tools import fetch_detector

        run = json.loads((ROOT / "benchmark/clean_install.json").read_bytes())
        expected = json.loads((ROOT / "benchmark/control.json").read_bytes())
        result = run["comparison"]
        self.assertTrue(result["passed"])
        self.assertEqual(result["differences"], [])
        self.assertEqual(result["checks"], len(expected))
        self.assertEqual(result["observed"], expected)
        self.assertEqual(run["model_sha256"], fetch_detector.SHA256)
        self.assertEqual(run["model_bytes"], fetch_detector.SIZE)
        self.assertEqual(run["hardware"]["circle_state_sha256"], weights.CONTROL["state"])
        self.assertEqual(run["hardware"]["models_exercised"], 12)
        self.assertEqual(run["test_installation"]["installation"], "fresh")
        self.assertTrue(run["test_installation"]["environment_verified"])
        self.assertTrue(all(run["probe_match"].values()))

    def test_weight_integrity(self):
        p = self.directory / "test.npz"
        values = {"test": np.array([0.0, 1.0], np.float32), "counter": np.array(2, np.int64)}
        np.savez_compressed(p, **values)
        with patch.dict(weights.CONTROL, state=weights.digest(values)):
            self.assertEqual(weights.read_circle(p)["counter"].shape, ())
            values["test"][0] = 1.0
            np.savez_compressed(p, **values)
            with self.assertRaisesRegex(ValueError, "parameter mismatch"):
                weights.read_circle(p)
            np.savez_compressed(p, unexpected=np.array([object()]))
            with self.assertRaises(ValueError):
                weights.read_circle(p)

    def test_missing_export(self):
        with self.assertRaisesRegex(ValueError, "Missing sar/assets"):
            weights.read_circle(self.directory / "absent.npz")

    def test_extract_only_requested_files(self):
        p = self.directory
        data = b"classifier bytes"
        files = {"test.pkl": dict(sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))}
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tf:
            for name in ("../unsafe", "home/ckpt/test.pkl", "home/ckpt/extra"):
                f = tarfile.TarInfo(name)
                f.size = len(data)
                tf.addfile(f, io.BytesIO(data))
        parts = []
        for k in range(0, len(buf.getvalue()), 13):
            part = p / str(k)
            part.write_bytes(buf.getvalue()[k : k + 13])
            parts.append(part)
        dest = p / "safe"
        dest.mkdir()
        download.unpack(parts, dest, files)
        self.assertEqual([i.name for i in dest.iterdir()], ["test.pkl"])
        self.assertFalse((p / "unsafe").exists())
        (dest / "test.pkl").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "differs"):
            download.unpack(parts, dest, files)
        self.assertEqual((dest / "test.pkl").read_bytes(), b"changed")

    def test_resume_torch_download(self):
        p = self.directory
        data = b"example CUDA wheel"
        sha = hashlib.sha256(data).hexdigest()
        (p / "torch.partial").write_bytes(data[:7])
        lock = p / "example"
        lock.write_text("torch @ https://download-r2.pytorch.org/torch.whl --hash=sha256:" + sha)
        response = io.BytesIO(data[7:])
        response.status = 206
        response.getheader = lambda key: f"bytes 7-{len(data) - 1}/{len(data)}"
        with (
            patch.object(install, "TORCH_BYTES", len(data)),
            patch.object(install, "urlopen", return_value=response) as get,
        ):
            path, _ = install.torch_wheel(p, lock)
            self.assertEqual(get.call_args.args[0].get_header("Range"), "bytes=7-")
            self.assertEqual(path.read_bytes(), data)
            self.assertEqual(install.torch_wheel(p, lock)[0], path)
            self.assertEqual(get.call_count, 1)

    def test_failed_download_does_not_install(self):
        with (
            patch.object(
                download, "FILES", {str(i): dict(bytes=1, sha256="bad") for i in range(10)}
            ),
            patch.object(download, "receive", side_effect=RuntimeError("network error")),
            patch.object(
                download.shutil, "disk_usage", return_value=type("Disk", (), {"free": 10**11})
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "network error"):
                download.install(self.directory)
            self.assertEqual(list((self.directory / "P89_tumen").iterdir()), [])

    def test_only_registered_model_directories(self):
        for name, rec in download.FILES.items():
            self.assertEqual(rec["file"], "P89_tumen/" + name)
            self.assertEqual(len(rec["sha256"]), 64)
