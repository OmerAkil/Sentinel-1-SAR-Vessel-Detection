"""Retrieve the original Tumen classifiers by digest, without executing a container."""

import argparse
import concurrent.futures as futures
import hashlib
import json
import os
from pathlib import Path
import shutil
import tarfile
import tempfile
import threading
import time
import urllib.request as http
from urllib.parse import urlsplit

PACKAGE = Path(__file__).resolve().parents[1]
LAYER = "1f122c7137538c932404919b3028d7186840476608840cf47ecdf7962c312560"
SIZE = 3457720003
PART = 16 * 1024**2
REGISTRY = "https://registry-1.docker.io/v2/sanxia04/heatmap/blobs/sha256:" + LAYER
AUTH = (
    "https://auth.docker.io/token?service=registry.docker.io&scope=repository:sanxia04/heatmap:pull"
)
FILES = {
    Path(k["file"]).name: k
    for k in json.loads((PACKAGE / "sar/assets/models.json").read_bytes())
    if k["group"] == "Classifier"
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(file):
    h = hashlib.sha256()
    with file.open("rb") as stream:
        for data in iter(lambda: stream.read(4 * 1024**2), b""):
            h.update(data)
    return h.hexdigest()


class HTTPS(http.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        require(urlsplit(newurl).scheme == "https", "HTTPS required")
        other = super().redirect_request(req, fp, code, msg, headers, newurl)
        if other:
            other.remove_header("Authorization")
        return other


class Source:
    def __init__(self):
        self.token = None
        self.lock = threading.Lock()
        self.since = 0

    def get(self, start, end):
        with self.lock:
            if not self.token or (time.monotonic() - self.since) > 180:
                with http.build_opener(HTTPS()).open(AUTH, timeout=40) as res:
                    self.token = json.load(res)["token"]
                    self.since = time.monotonic()
            token = self.token
        request = http.Request(
            REGISTRY, headers={"Accept-Encoding": "identity", "Range": f"bytes={start}-{end - 1}"}
        )
        request.add_unredirected_header("Authorization", "Bearer " + token)
        with http.build_opener(HTTPS()).open(request, timeout=100) as response:
            require(
                response.status == 206
                and response.getheader("Content-Range") == f"bytes {start}-{end - 1}/{SIZE}",
                "Remote server did not confirm the requested byte range",
            )
            data = response.read(end - start + 1)
        require(len(data) == end - start, "Truncated model transfer")
        return data


def part_file(root, i):
    return root / f"{i:05d}.chunk"


def receive(root, workers):
    source = Source()
    require(1 <= workers <= 6, "Use one to six download workers")

    def task(i):
        path = part_file(root, i)
        start = i * PART
        end = min(SIZE, start + PART)
        if path.is_file() and path.stat().st_size == end - start and not path.is_symlink():
            return path
        for attempt in range(5):
            try:
                contents = source.get(start, end)
                break
            except Exception as exc:
                if attempt == 4:
                    raise RuntimeError(
                        f"Classifier download stopped at chunk {i + 1} ({type(exc).__name__}, HTTP {getattr(exc, 'code', 'unavailable')}). Rerun to resume."
                    ) from None
                with source.lock:
                    source.token = None
                time.sleep(min(10, 2**attempt))
        with tempfile.NamedTemporaryFile(dir=root, delete=False) as f:
            f.write(contents)
        os.replace(f.name, path)
        return path

    count = (SIZE + PART - 1) // PART
    h = hashlib.sha256()
    with futures.ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(task, i) for i in range(count)]
        try:
            for i, job in enumerate(jobs, 1):
                h.update(job.result().read_bytes())
                if i % 10 == 0 or i == count:
                    print(f"Classifier layer {i} / {count} chunks", flush=True)
        finally:
            for job in jobs:
                job.cancel()
    if h.hexdigest() != LAYER:
        root.rename(root.with_name("unverified-" + str(time.time_ns())))
        raise ValueError(
            "Classifier layer hash mismatch. Quarantined the partial data. Please retry."
        )
    return [part_file(root, i) for i in range(count)]


class Sequence:
    """Stream already verified files as one compressed tar without another disk copy."""

    def __init__(self, paths):
        self.paths = iter(paths)
        self.stream = None

    def read(self, n):
        out = bytearray()
        while len(out) < n:
            if self.stream is None:
                nxt = next(self.paths, None)
                if nxt is None:
                    break
                self.stream = nxt.open("rb")
            data = self.stream.read(n - len(out))
            if not data:
                self.close()
            out.extend(data)
        return bytes(out)

    def close(self):
        if self.stream is not None:
            self.stream.close()
            self.stream = None


def good(path, info):
    return (
        path.is_file()
        and not path.is_symlink()
        and path.stat().st_size == info["bytes"]
        and digest(path) == info["sha256"]
    )


def unpack(parts, folder, files):
    source = Sequence(parts)
    names = {"home/ckpt/" + name: name for name in files}
    seen = set()
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        try:
            with tarfile.open(fileobj=source, mode="r|gz", bufsize=1024**2) as archive:
                for m in archive:
                    name = names.get(m.name)
                    if not name:
                        continue
                    info = files[name]
                    require(
                        m.isfile() and m.size == info["bytes"] and name not in seen,
                        "Unexpected classifier archive member",
                    )
                    seen.add(name)
                    if good(folder / name, info):
                        continue
                    dest = Path(tmp) / name
                    with archive.extractfile(m) as src, dest.open("xb") as out:
                        shutil.copyfileobj(src, out, 2**20)
                    require(good(dest, info), "Invalid classifier data: " + name)
                    print("Verified", name, flush=True)
        finally:
            source.close()
        require(seen == set(files), "Missing models in verified layer")
        for name in files:
            new = Path(tmp) / name
            dest = folder / name
            if new.exists():
                require(
                    not dest.exists() and not dest.is_symlink(), "Existing file differs: " + name
                )
                new.rename(dest)


def install(models, workers=3):
    require(len(FILES) == 10, "Expected ten classifiers")
    folder = models / "P89_tumen"
    folder.mkdir(parents=True, exist_ok=True)
    require(not folder.is_symlink(), "Use a local folder")
    missing = []
    for name, info in FILES.items():
        if not good(folder / name, info):
            require(
                not (folder / name).exists() and not (folder / name).is_symlink(),
                "Existing checkpoint differs: " + name,
            )
            missing.append(name)
    if not missing:
        print("All ten classifiers already verified. No download required.")
        return
    cache = models / (".download-" + LAYER[:16])
    cache.mkdir(exist_ok=True)
    require(not cache.is_symlink(), "Use a local cache")
    remaining = sum(FILES[n]["bytes"] for n in missing) + SIZE + 128 * 1024**2
    for i in range((SIZE + PART - 1) // PART):
        p = part_file(cache, i)
        if p.is_file() and not p.is_symlink() and p.stat().st_size == min(PART, SIZE - i * PART):
            remaining -= p.stat().st_size
    require(
        shutil.disk_usage(cache).free > remaining,
        "Free about 5 GiB to install the original classifier files",
    )
    print(
        "Retrieving only the verified classifier data layer from sanxia04/heatmap (3.46 GB).",
        flush=True,
    )
    parts = receive(cache, workers)
    unpack(parts, folder, FILES)
    require(all(good(folder / name, spec) for name, spec in FILES.items()), "Incomplete model set")
    for f in parts:
        f.unlink()
    if not any(cache.iterdir()):
        cache.rmdir()
    print("All ten original classifier hashes verified.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    try:
        install(args.models, args.workers)
    except (ValueError, RuntimeError, OSError, tarfile.TarError) as exc:
        parser.exit(1, "Stopped: " + str(exc) + "\n")
