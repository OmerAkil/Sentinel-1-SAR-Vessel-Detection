"""Read a local official link list. Never store a signed request in a receipt."""

import hashlib
import re
import shutil
import time
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, build_opener

from .acquire import NoRedirect
from .frozen import require

LIMIT = 6 * 2**30
HOST = "xview3downloads.xview.us"


def entry(text, sid):
    require(re.fullmatch("[0-9a-f]{16}p", sid), "Unexpected public ID")
    checksum = re.compile(r"\bchecksum\s*=\s*sha-?1\s*=\s*([a-fA-F0-9]{40})\b", re.I)
    links = list(re.finditer(r'https?://[^\s<>"\']+', text))
    found = {}
    for j, m in enumerate(links):
        url = m.group()
        u = urlsplit(url)
        if not u.path.endswith("/" + sid + ".tar.gz"):
            continue
        require(
            u.scheme == "https"
            and u.netloc.lower() == HOST
            and not u.fragment
            and re.fullmatch(r"/(?:[A-Za-z0-9_-]+/)*" + sid + r"\.tar\.gz", u.path),
            "Unrecognized archive host/path",
        )
        stop = links[j + 1].start() if j + 1 < len(links) else len(text)
        matches = checksum.findall(text[m.end() : stop])
        require(len(matches) == 1, "Ambiguous or missing SHA-1 for " + sid)
        found[matches[0].lower()] = url
    require(len(found) == 1, "Need one official link and SHA-1 in public.txt for " + sid)
    return next(iter(found.items()))


def digest(p):
    h = hashlib.sha1()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url, t, report, opener):
    for j in range(5):
        offset = t.stat().st_size if t.exists() else 0
        require(0 <= offset < LIMIT, "Invalid native partial size")
        headers = {"Accept-Encoding": "identity"}
        if offset:
            headers["Range"] = "bytes=%d-" % offset
        try:
            with opener.open(Request(url, headers=headers), timeout=100) as res:
                require(res.status in (200, 206), "Native server response")
                if res.status == 200:
                    offset = 0
                total = int(res.headers["Content-Length"]) + offset
                require(
                    offset < total <= LIMIT
                    and res.headers.get("Content-Encoding", "identity") == "identity",
                    "Unexpected archive size or encoding",
                )
                if res.status == 206:
                    require(
                        res.headers.get("Content-Range")
                        == "bytes %d-%d/%d" % (offset, total - 1, total),
                        "Incorrect resume range",
                    )
                require(
                    shutil.disk_usage(t.parent).free > total - offset + 8 * 2**30,
                    "Insufficient space for native file",
                )
                count = offset
                with t.open("ab" if offset else "wb") as f:
                    while count < total:
                        block = res.read(min(2**20, total - count))
                        if not block:
                            raise EOFError("Short native file")
                        f.write(block)
                        report["received_bytes"] += len(block)
                        count += len(block)
                        if count // (256 * 2**20) > (count - len(block)) // (256 * 2**20):
                            print(
                                "Native archive",
                                round(count / 1e6),
                                "of",
                                round(total / 1e6),
                                "MB",
                                flush=True,
                            )
                return
        except (OSError, EOFError, HTTPError) as exc:
            code = getattr(exc, "code", 0)
            if isinstance(exc, HTTPError):
                exc.close()
            why = str(code or type(exc).__name__)
            if code in (401, 403, 404, 416) or j == 4:
                break
            time.sleep(2**j)
    raise RuntimeError(
        "Native transfer failed ("
        + why
        + "). Refresh public.txt or stage the original archive locally."
    ) from None


def get(links, sid, work):
    require(sid, "--links requires --scene-id")
    checksum, url = entry(links.read_text(encoding="utf-8-sig"), sid)
    archive = work / (sid + ".tar.gz")
    fetch(url, archive, dict(received_bytes=0), build_opener(NoRedirect()))
    require(digest(archive) == checksum, "Official archive checksum mismatch")
    return archive
