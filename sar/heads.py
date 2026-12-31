"""Uniform autocast-disabled inference; reject invalid maps without replacement."""

import json
import numpy as np

KEYS = [
    "CENTERNET_OUTPUT_OBJECTNESS_MAP",
    "CENTERNET_OUTPUT_VESSEL_MAP",
    "CENTERNET_OUTPUT_FISHING_MAP",
    "CENTERNET_OUTPUT_SIZE",
    "CENTERNET_OUTPUT_OFFSET",
]


def summary(value):
    value = np.asarray(value)
    finite = np.isfinite(value)
    good = value[finite]
    return {
        "shape": list(value.shape),
        "dtype": str(value.dtype),
        "all_finite": bool(finite.all()),
        "nan": int(np.isnan(value).sum()),
        "positive_inf": int(np.isposinf(value).sum()),
        "negative_inf": int(np.isneginf(value).sum()),
        "finite_min": float(good.min()) if good.size else None,
        "finite_max": float(good.max()) if good.size else None,
    }


class InvalidInferenceMaps(FloatingPointError):
    def __init__(self, details):
        self.details = details
        super().__init__(
            "Invalid autocast-disabled inference maps; no replacement or fallback applied: "
            + json.dumps(details, allow_nan=False)
        )


def forward(model, x, torch):
    if model.training or x.dtype != torch.float32:
        raise ValueError("Inference requires eval mode and float32 input tensors")
    # This is the only forward path for every tile, including all-NoData tiles.
    with torch.no_grad(), torch.cuda.amp.autocast(enabled=False):
        pred = model(x)
    missing = [k for k in KEYS if k not in pred]
    if missing:
        raise InvalidInferenceMaps({"missing_heads": missing})
    expected = (len(x), 6, int(x.shape[-2]) // 2, int(x.shape[-1]) // 2)
    # Same head order, cast, concatenation and CPU transfer as the original worker.
    result = torch.cat([pred[k].float() for k in KEYS], dim=1).cpu().numpy()
    result = np.ascontiguousarray(result, dtype=np.float32)
    if (
        result.shape != expected
        or not np.isfinite(result).all()
        or any(pred[k].dtype != torch.float32 for k in KEYS)
    ):
        details = {
            "expected_shape": list(expected),
            "packed": summary(result),
            "heads": {
                k: {**summary(pred[k].float().cpu().numpy()), "model_dtype": str(pred[k].dtype)}
                for k in KEYS
            },
        }
        raise InvalidInferenceMaps(details)
    return result
