"""No remote requests or actual model data required."""

import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

from tools import fetch_detector as model


class DetectorInstall(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / model.NAME
        self.data = b"sample data"
        for name, value in (
            ("SIZE", len(self.data)),
            ("SHA256", hashlib.sha256(self.data).hexdigest()),
        ):
            p = patch.object(model, name, value)
            p.start()
            self.addCleanup(p.stop)
        stub = patch.object(model, "build_opener")
        self.request = stub.start().return_value.open
        self.addCleanup(stub.stop)

    def response(self, data):
        reply = io.BytesIO(data)
        reply.status = 200
        reply.geturl = lambda: "https://example.org/model"
        self.request.return_value = reply

    def test_verified_download_and_reuse(self):
        self.response(self.data)
        model.install(self.path)
        self.assertEqual(self.data, self.path.read_bytes())
        model.install(self.path)
        self.request.assert_called_once_with(model.SOURCE, timeout=120)

    def test_invalid_local_copy_preserved(self):
        self.path.write_bytes(b"!" * len(self.data))
        with self.assertRaisesRegex(ValueError, "checksum"):
            model.install(self.path)
        self.request.assert_not_called()
        self.assertEqual(self.path.read_bytes(), b"!" * len(self.data))

    def test_incomplete_incorrect_and_excess_data(self):
        for payload in (self.data[:-1], self.data[::-1], self.data + b"x"):
            self.response(payload)
            with self.assertRaises(ValueError):
                model.install(self.path)
            self.assertEqual(list(self.path.parent.iterdir()), [])

    def test_missing_release_leaves_no_partial_file(self):
        self.request.side_effect = HTTPError(model.SOURCE, 404, "no asset", {}, None)
        with self.assertRaises(HTTPError):
            model.install(self.path)
        self.assertEqual(list(self.path.parent.iterdir()), [])
