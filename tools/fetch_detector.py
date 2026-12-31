"""Install the pinned CircleNet tensor archive without loading a checkpoint."""

import hashlib
import sys
import tempfile
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, build_opener

NAME = "circlenet-b4.npz"
OUTPUT = Path(__file__).resolve().parents[1] / "sar" / "assets" / NAME
SOURCE = (
    "https://github.com/OmerAkil/Sentinel-1-SAR-Vessel-Detection/releases/download/v0.1.0/" + NAME
)
SIZE = 73_289_798
SHA256 = "b8b085b77fa062f2c0f6b12621983eda30a469c07884f20065faa939788b94ad"


class HTTPSOnly(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urlsplit(newurl).scheme != "https":
            raise ValueError("The model source requires HTTPS")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def verify(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size != SIZE:
        raise ValueError("Expected the unmodified CircleNet release file. See docs/models.md.")
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            h.update(block)
    if h.hexdigest() != SHA256:
        raise ValueError("CircleNet archive checksum mismatch. See docs/models.md.")


def install(path=OUTPUT):
    if path.exists() or path.is_symlink():
        verify(path)
        print("Existing CircleNet release file verified.")
        return
    print("Retrieving CircleNet-B4 from the v0.1.0 release (73.3 MB).", flush=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        part = Path(tmp) / NAME
        with build_opener(HTTPSOnly()).open(SOURCE, timeout=120) as reply, part.open("xb") as f:
            if reply.status != 200 or urlsplit(reply.geturl()).scheme != "https":
                raise ValueError("Unexpected response from the model source.")
            while block := reply.read(1024**2):
                if f.tell() + len(block) > SIZE:
                    raise ValueError("Model transfer exceeded its expected size.")
                f.write(block)
        verify(part)
        if path.exists() or path.is_symlink():
            verify(path)
        else:
            part.rename(path)
    print("CircleNet model downloaded and verified.")


if __name__ == "__main__":
    try:
        install()
    except HTTPError as e:
        sys.exit(
            f"Model download failed (HTTP {e.code}). See docs/models.md for manual installation."
        )
    except (ValueError, OSError) as e:
        sys.exit("CircleNet setup stopped. " + str(e))
