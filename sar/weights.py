"""Read the tensor-only CircleNet export. No Python objects or training data."""

import hashlib
import json
import re
from zipfile import ZipFile, BadZipFile
import numpy as np
from .v2 import ASSETS, check

CONTROL = json.loads((ASSETS / "circle.json").read_bytes())
CIRCLE = ASSETS / "circlenet-b4.npz"


def digest(arrays):
    """Same ordered tensor digest as the trained reference, preserving scalar shapes."""
    h = hashlib.sha256()
    for name, a in sorted(arrays.items()):
        check(re.fullmatch(r"[A-Za-z0-9_.]+", name), "Invalid tensor name")
        check(a.dtype in (np.float32, np.int64) and np.isfinite(a).all(), "Invalid tensor " + name)
        for text in (name, str(a.dtype), str(a.shape)):
            h.update(text.encode())
        h.update(a.tobytes(order="C"))
    return h.hexdigest()


def arrays_of(state):
    return {key: value.detach().cpu().contiguous().numpy() for key, value in sorted(state.items())}


def read_circle(path):
    check(path.is_file(), "Missing sar/assets/circlenet-b4.npz. Use a complete distribution.")
    try:
        with ZipFile(path) as z:
            members = z.infolist()
            check(
                0 < len(members) <= 4000 and sum(i.file_size for i in members) <= 90 * 1024**2,
                "Unexpected CircleNet archive size",
            )
            names = [i.filename for i in members]
            check(
                len(set(names)) == len(names)
                and all(re.fullmatch(r"[A-Za-z0-9_.]+\.npy", n) for n in names),
                "Unexpected CircleNet archive entry",
            )
        with np.load(path, allow_pickle=False) as data:
            arrays = {key: data[key] for key in data.files}
    except (BadZipFile, EOFError, OSError) as exc:
        raise ValueError("Unreadable CircleNet export") from exc
    check(digest(arrays) == CONTROL["state"], "CircleNet parameter mismatch")
    return arrays


def apply_circle(net, path):
    import torch

    arrays = read_circle(path)
    expected = net.state_dict()
    check(set(arrays) == set(expected), "Unexpected CircleNet layer names")
    tensors = {k: torch.from_numpy(v) for k, v in arrays.items()}
    for k, t in tensors.items():
        check(
            t.shape == expected[k].shape and t.dtype == expected[k].dtype, "Model differs at " + k
        )
    net.load_state_dict(tensors, strict=True)
    check(
        digest(arrays_of(net.state_dict())) == CONTROL["state"],
        "Loaded CircleNet parameters differ",
    )
    return net
