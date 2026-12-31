"""Original PyTorch models. No network calls or downloads during device checks."""

import gc
import hashlib
import json
import math
import os
import sys
from pathlib import Path
import numpy as np

from . import v2, circle
from .weights import CIRCLE, CONTROL, apply_circle, read_circle, digest, arrays_of
from .v2 import ASSETS, check, sha

SPEC = json.loads((ASSETS / "models.json").read_bytes())


def classifier_files():
    return {Path(s["file"]).name: s for s in SPEC if s["group"] == "Classifier"}


def verify_models(folder):
    check(len(SPEC) == 11 and len(classifier_files()) == 10, "Invalid frozen model list")
    check(sha(ASSETS / "model_weights.npz") == v2.WEIGHT_HASH, "V2 weights changed")
    missing = [r["file"] for r in classifier_files().values() if not (folder / r["file"]).is_file()]
    check(
        not missing,
        f"Missing {len(missing)} required classifier files under {folder}. See docs/models.md. "
        + ", ".join(missing[:2]),
    )
    check(SPEC[0]["state_sha256"] == CONTROL["state"], "Different model fingerprint")
    read_circle(CIRCLE)
    for r in classifier_files().values():
        path = folder / r["file"]
        check(
            path.stat().st_size == r["bytes"] and sha(path) == r["sha256"],
            "Weight file differs from the original: " + r["file"],
        )


def require_cuda(torch):
    check(
        torch.cuda.is_available() and torch.version.cuda,
        "A CUDA-capable NVIDIA GPU and CUDA PyTorch are required. Check the GPU driver and the installed PyTorch build.",
    )
    check(torch.backends.cudnn.is_available(), "cuDNN is unavailable to PyTorch")
    check(
        not os.environ.get("NVIDIA_TF32_OVERRIDE"),
        "Unset NVIDIA_TF32_OVERRIDE to preserve the model-specific settings",
    )
    props = torch.cuda.get_device_properties(0)
    return dict(
        gpu=props.name,
        gpu_bytes=props.total_memory,
        capability=list(torch.cuda.get_device_capability(0)),
        cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(),
        torch=str(torch.__version__),
        numpy=np.__version__,
        python=sys.version.split()[0],
    )


def preflight(folder):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "Install the CUDA runtime from the Windows setup script. " + str(exc)
        ) from exc
    report = require_cuda(torch)
    print(
        "NVIDIA GPU:",
        report["gpu"],
        "| PyTorch",
        report["torch"],
        "| CUDA",
        report["cuda"],
        flush=True,
    )
    check(
        torch.__version__.split("+")[0] == "1.10.0",
        "Use the reference PyTorch 1.10.0 CUDA environment",
    )
    verify_models(folder)
    from . import classify, build_model  # noqa: F401
    import torchvision, timm
    import scipy, rasterio, pyogrio, pyproj, shapely

    report.update(
        torchvision=str(torchvision.__version__),
        timm=timm.__version__,
        scipy=scipy.__version__,
        rasterio=rasterio.__version__,
        pyogrio=pyogrio.__version__,
        pyproj=pyproj.__version__,
        shapely=shapely.__version__,
    )
    report["weights_checked"] = 12
    report["circle_state_sha256"] = CONTROL["state"]
    report["model_list_sha256"] = sha(ASSETS / "models.json")
    report["batch_sizes"] = dict(v2=1, circle=2, classifiers=8)
    report["tf32"] = dict(v2=False, circle=True, classifiers=False)
    return report


def circle_model():
    import torch
    from .build_model import build_model

    # Restore CircleNet's own lab settings after the stricter V2 arithmetic.
    torch.cuda.empty_cache()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    check(
        not torch.is_autocast_enabled()
        and torch.backends.cudnn.allow_tf32
        and torch.backends.cuda.matmul.allow_tf32,
        "CircleNet arithmetic changed",
    )
    net = build_model().to("cuda").eval()
    check(sum(p.numel() for p in net.parameters()) == 19557918, "Unexpected CircleNet model")
    return apply_circle(net, CIRCLE)


def infer_circle(net, tiles):
    import torch
    from .heads import forward

    x = torch.from_numpy(circle.normalize(tiles)).to("cuda")
    return forward(net, x, torch)


def circle_bank(raw, domain, work, folder):
    import torch

    net = circle_model()

    def predict(top, columns, active=net):
        tiles = np.full((len(columns), 2, 768, 768), -32768.0, "f4")
        for j, left in enumerate(columns):
            crop = raw[:, top : top + 768, left : left + 768]
            tiles[j, :, : crop.shape[1], : crop.shape[2]] = crop
        return infer_circle(active, tiles)

    root = work / "circle"
    h, w = domain.shape
    state = circle.aggregate(root, CONTROL["checkpoint"], h, w, predict, batch=CONTROL["batch"])
    check(
        state["status"] == "complete" and state["tiles"] == math.ceil(h / 512) * math.ceil(w / 512),
        "Incomplete CircleNet scan",
    )
    check(digest(arrays_of(net.state_dict())) == CONTROL["state"], "CircleNet state changed")
    del predict, net
    gc.collect()
    torch.cuda.empty_cache()
    info = circle.extract_candidates(root, state, domain, limit=100000)
    info["tiles"] = state["tiles"]
    with np.load(root / "candidates.npz", allow_pickle=False) as f:
        return dict(f), info


def exercise(folder, report):
    """One real forward pass per CUDA network on deterministic test tensors."""
    import torch
    from . import classify

    print("Testing V2 on the archived tile", flush=True)
    fn, err = v2.model()
    report["v2_max_error"] = err
    del fn
    print("Testing CircleNet, batch size 2", flush=True)
    net = circle_model()
    rng = np.random.RandomState(107)
    tiles = rng.normal(-20, 5, size=(2, 2, 768, 768)).astype("f4")
    y = infer_circle(net, tiles)
    check(y.shape == (2, 6, 384, 384) and np.isfinite(y).all(), "Unexpected CircleNet result")
    check(
        digest(arrays_of(net.state_dict())) == CONTROL["state"],
        "CircleNet state changed during inference",
    )
    report["circle_probe_sha256"] = hashlib.sha256(y.tobytes()).hexdigest()
    del net, y, tiles
    gc.collect()
    torch.cuda.empty_cache()
    print("Testing ten classifiers, batch size 8", flush=True)
    chips = rng.randint(0, 256, size=(8, 2, 224, 224), dtype=np.uint8)
    probs = classify.score(chips, folder / "P89_tumen")
    check(
        probs.shape == (8, 10) and np.isfinite(probs).all() and ((probs >= 0) & (probs <= 1)).all(),
        "Invalid classifier responses",
    )
    torch.cuda.synchronize()
    report["classifier_probe_sha256"] = hashlib.sha256(probs.tobytes()).hexdigest()
    report["models_exercised"] = 12
    report["peak_gpu_bytes"] = torch.cuda.max_memory_allocated()
    return report
