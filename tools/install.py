"""Isolated Windows setup. Keep verified progress when a large transfer fails."""

import hashlib
import contextlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from urllib.parse import urlsplit, unquote
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
VENV = ROOT / ".venv"
PYTHON = VENV / "Scripts" / "python.exe"
BASE = ROOT / "_runtime"
REQUIREMENTS = ROOT / "requirements"
TORCH_BYTES = 2442266644


def require(ok, message):
    if not ok:
        raise ValueError(message)


def checksum(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda: f.read(4 * 1024**2), b""):
            h.update(data)
    return h.hexdigest()


def torch_wheel(root, lock):
    (line,) = [s for s in lock.read_text().splitlines() if s.startswith("torch @ ")]
    _, _, url, field = line.split()
    expected = field.split("sha256:")[1]
    parts = urlsplit(url)
    require(
        parts.scheme == "https" and parts.netloc == "download-r2.pytorch.org",
        "Unexpected PyTorch source",
    )
    path = root / unquote(parts.path.split("/")[-1])
    if path.exists():
        require(checksum(path) == expected, "Unexpected existing PyTorch file")
        return path, field
    partial = path.with_suffix(".partial")
    for attempt in range(5):
        try:
            start = partial.stat().st_size if partial.exists() else 0
            if start >= TORCH_BYTES:
                break
            print("Retrieving CUDA PyTorch", start // 1000000, "of 2442 MB", flush=True)
            headers = {"Accept-Encoding": "identity"}
            if start:
                headers["Range"] = f"bytes={start}-"
            with urlopen(Request(url, headers=headers), timeout=120) as reply:
                if reply.status == 200:
                    start = 0
                else:
                    require(
                        reply.status == 206
                        and reply.getheader("Content-Range")
                        == f"bytes {start}-{TORCH_BYTES - 1}/{TORCH_BYTES}",
                        "Unexpected PyTorch transfer range",
                    )
                with partial.open("ab" if start else "wb") as f:
                    while data := reply.read(2**20):
                        f.write(data)
                        require(f.tell() <= TORCH_BYTES, "Unexpected PyTorch file size")
                        if f.tell() // (2**20) % 200 == 0:
                            print(f.tell() // 1000000, "MB", flush=True)
            if partial.stat().st_size == TORCH_BYTES:
                break
        except OSError:
            if attempt == 4:
                raise
            time.sleep(2**attempt)
    require(partial.stat().st_size == TORCH_BYTES, "Incomplete transfer. Please rerun setup.")
    if checksum(partial) != expected:
        partial.unlink()
        raise ValueError("PyTorch checksum mismatch. Please retry.")
    partial.rename(path)
    return path, field


def child(*cmd):
    subprocess.run([str(PYTHON), "-I", "-B", "-u", "-X", "utf8", *map(str, cmd)], check=True)


def pip(lock, binary=True):
    flags = ["--only-binary=:all:"] if binary else ["--no-build-isolation"]
    child(
        "-m",
        "pip",
        "--isolated",
        "--disable-pip-version-check",
        "--no-cache-dir",
        "--retries",
        "5",
        "--timeout",
        "90",
        "install",
        "--no-deps",
        "--no-compile",
        "--require-hashes",
        *flags,
        "-r",
        lock,
    )


@contextlib.contextmanager
def install_temp():
    old = {key: os.environ.get(key) for key in ("TMP", "TEMP", "TMPDIR")}
    with tempfile.TemporaryDirectory(dir=BASE) as work:
        try:
            for key in old:
                os.environ[key] = work
            yield Path(work)
        finally:
            for key, value in old.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value


def install():
    require(
        sys.version_info[:3] == (3, 9, 25) and sys.maxsize > 2**32 and sys.platform == "win32",
        "Launch setup_windows.cmd on Windows x64",
    )
    os.chdir(ROOT)
    require(
        Path(sys.executable).resolve().parent == (BASE / "python").resolve(),
        "Unexpected base interpreter",
    )
    bootstrap, cuda, geo = [
        REQUIREMENTS / (name + "-win39.lock") for name in ("bootstrap", "cuda", "geo")
    ]
    signature = hashlib.sha256(b"".join(p.read_bytes() for p in (bootstrap, cuda, geo))).hexdigest()
    receipt = VENV / "installed.txt"
    if not PYTHON.is_file():
        require(
            not VENV.exists() or (VENV / "pyvenv.cfg").is_file(), "Unexpected existing .venv folder"
        )
        subprocess.run([sys.executable, "-I", "-m", "venv", str(VENV)], check=True)
    child(
        "-c",
        "import sys,site,pathlib; p=pathlib.Path; assert sys.prefix!=sys.base_prefix and p(sys.prefix).resolve()==p('.venv').resolve() and p(sys.base_prefix).resolve()==p('_runtime/python').resolve() and not site.ENABLE_USER_SITE",
    )
    if not receipt.is_file() or receipt.read_text().strip() != signature:
        print("Installing pinned dependencies in .venv")
        require(
            shutil.disk_usage(ROOT).free > 10 * 1024**3, "Free at least 10 GiB for the installation"
        )
        with install_temp() as work:
            pip(bootstrap)
            wheel, field = torch_wheel(BASE, cuda)
            local = Path(work) / "cuda.lock"
            local.write_text(
                "\n".join(
                    ("torch @ " + wheel.as_uri() + " " + field)
                    if line.startswith("torch @ ")
                    else line
                    for line in cuda.read_text().splitlines()
                )
                + "\n",
                encoding="utf8",
            )
            pip(local, binary=False)
            pip(geo)
            child("-m", "pip", "--isolated", "--disable-pip-version-check", "check")
            receipt.write_text(signature + "\n")
            wheel.unlink()
    else:
        print("Dependency installation already completed.")
        child("-m", "pip", "--isolated", "--disable-pip-version-check", "check")
    child(
        "-c",
        "import sys; sys.path.insert(0,'.'); import torch; from sar.cuda import require_cuda; from sar.weights import read_circle,CIRCLE; print('CUDA',require_cuda(torch)['gpu']); read_circle(CIRCLE); print('CircleNet tensor checksum verified')",
    )
    child("tools/fetch_classifiers.py", "--models", "models")


if __name__ == "__main__":
    try:
        install()
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
        print("Setup stopped.", exc, file=sys.stderr)
        sys.exit(1)
