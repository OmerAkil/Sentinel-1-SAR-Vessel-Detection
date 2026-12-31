"""Anonymous Planetary Computer access. The short-lived token stays in memory."""

import json
import threading
import time
from urllib import request as http

from .frozen import require

BASE = "https://sentinel1euwestrtc.blob.core.windows.net/sentinel1-grd-rtc/GRD/"
TOKEN = (
    "https://planetarycomputer.microsoft.com/api/sas/v1/token/sentinel1euwestrtc/sentinel1-grd-rtc"
)


class NoRedirect(http.HTTPRedirectHandler):
    def redirect_request(self, *args):
        raise ValueError("Unexpected HTTP redirect")


class PublicFile:
    def __init__(self):
        self.lock = threading.Lock()
        self.sas = None
        self.when = 0
        self.access = http.build_opener(NoRedirect())

    def key(self, stale):
        with self.lock:
            if self.sas is None or self.sas == stale or time.monotonic() - self.when > 1500:
                with self.access.open(TOKEN, timeout=40) as f:
                    require(f.status == 200, "Public token unavailable")
                    s = json.load(f)["token"]
                require(
                    s and not any(c in s for c in ["#", "\r", "\n", " "]), "Invalid public token"
                )
                self.sas = s.lstrip("?")
                self.when = time.monotonic()
            return self.sas
