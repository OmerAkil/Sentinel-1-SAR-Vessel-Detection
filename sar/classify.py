"""Ten frozen third-place classifier votes on fresh VV/VH chips."""

import pickle
import numpy as np
import torch
from torch import nn
from .frozen import require
from .v2 import sha
from .cuda import classifier_files
from .models.resnet_ibn_a import resnet101_ibn_a


class ModelReader(pickle.Unpickler):
    allowed = {
        "torch._utils._rebuild_tensor_v2",
        "torch.FloatStorage",
        "torch.LongStorage",
        "numpy.dtype",
        "numpy.core.multiarray.scalar",
        "collections.OrderedDict",
        "_codecs.encode",
    }

    def find_class(self, module, name):
        require(module + "." + name in self.allowed, "Unexpected object in verified state")
        return super().find_class(module, name)


class Reader:
    Unpickler = ModelReader
    load = pickle.load


def model(folder, name, desc):
    p = folder / name
    require(
        p.stat().st_size == desc["bytes"] and sha(p) == desc["sha256"], "Classifier hash mismatch"
    )
    obj = torch.load(str(p), map_location="cpu", pickle_module=Reader)
    require(set(obj) == {"epoch", "model_state"}, "Unexpected checkpoint")
    net = resnet101_ibn_a(pretrained=False, num_classes=1000)
    net.conv1 = nn.Conv2d(2, 64, 7, stride=2, padding=3, bias=False)
    net.fc = nn.Sequential(nn.Dropout(p=0.5), nn.Linear(2048, 3))
    sd = obj["model_state"]
    for k, v in net.state_dict().items():
        require(
            v.dtype == sd[k].dtype
            and v.shape == sd[k].shape
            and torch.isfinite(sd[k]).all().item(),
            "Bad parameter " + k,
        )
    net.load_state_dict(sd, strict=True)
    return net.eval().requires_grad_(False)


@torch.no_grad()
def score(chips, folder):
    from .torch_v2 import numerical_policy

    require(torch.cuda.is_available(), "CUDA required")
    numerical_policy()
    require(
        chips.dtype == np.uint8 and chips.shape[1:] == (2, 224, 224) and len(chips) > 0,
        "Invalid chip table",
    )
    nets = classifier_files()
    require(len(nets) == 10, "Missing classifier")
    result = np.empty((len(chips), 10), np.float32)
    for j, name in enumerate(sorted(nets)):
        net = model(folder, name, nets[name]).to("cuda")
        for i in range(0, len(chips), 8):
            a = chips[i : i + 8]
            x = torch.from_numpy(((a.astype(np.float64) / 255.0 - 0.5) * 2.0).astype("f4")).to(
                "cuda"
            )
            logits = net(x)
            require(torch.isfinite(logits).all().item(), "Nonfinite classifier result")
            result[i : i + len(a), j] = logits[:, 0].sigmoid().cpu().numpy()
        print("Classifier", j + 1, "of 10 complete", flush=True)
        del net
    return result
