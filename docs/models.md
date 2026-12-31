# Model availability and checks

The application requires two detectors and ten classifiers. There is no reduced inference mode. The model list and digests are recorded in [models.json](../sar/assets/models.json) and [circle.json](../sar/assets/circle.json).

| Model | Local source | Integrity check |
|---|---|---|
| V2 U-Net | sar/assets/model_weights.npz | File digest and a numerical test on a fixed tile |
| CircleNet-B4 | sar/assets/circlenet-b4.npz | Names, types, shapes and SHA-256 across all parameters and buffers |
| Ten ResNet-101 IBN classifiers | models/P89_tumen | Expected byte count and SHA-256 before loading each checkpoint |

## Detector licenses

The [MIT License](../LICENSE) covers OmerAkil’s rights in both of the following v0.1.0 detector files. For this grant, the term “Software” includes these weights to the extent of those rights.

| File | SHA-256 of the distributed file |
|---|---|
| [V2 U-Net](../sar/assets/model_weights.npz) | `58af3755e5d375de9d1a701cfc011904b4018cfba771bb2396b1b82023b79609` |
| [CircleNet-B4](https://github.com/OmerAkil/Sentinel-1-SAR-Vessel-Detection/releases/download/v0.1.0/circlenet-b4.npz) | `b8b085b77fa062f2c0f6b12621983eda30a469c07884f20065faa939788b94ad` |

CircleNet-B4 uses an EfficientNet encoder fine-tuned for vessel detection. Its pretrained initialization retains the [upstream Apache 2.0 terms](TIMM_APACHE_2.0.txt). Keep the applicable [notices and modification history](sources.md#software-and-models) with redistributed files. The ten classifier checkpoints come from a separate provider and fall outside this grant.

## Installing CircleNet

V2 ships with the source. The [model installer](../tools/fetch_detector.py) checks for the CircleNet-B4 archive under sar/assets. If the file is missing, it requests the v0.1.0 GitHub release asset over HTTPS. It verifies the file size and SHA-256 digest before installation. The inference code independently checks all 868 tensors against the trained state.

If automatic download is unavailable, get [circlenet-b4.npz](https://github.com/OmerAkil/Sentinel-1-SAR-Vessel-Detection/releases/download/v0.1.0/circlenet-b4.npz) from the [v0.1.0 release](https://github.com/OmerAkil/Sentinel-1-SAR-Vessel-Detection/releases/tag/v0.1.0). Save the file in `sar/assets/` and run `setup_windows.cmd` again. A failed checksum stops setup without replacing an existing file.

| CircleNet-B4 export | Expected value |
|---|---|
| File size | 73,289,798 bytes |
| File SHA-256 | b8b085b77fa062f2c0f6b12621983eda30a469c07884f20065faa939788b94ad |
| Tensor state SHA-256 | 8bc07b3c92512926f0466387b38f0973a98f23713413daae7e2b5acc969aff9f |

The export contains parameters and buffers from epoch 10. The original training checkpoint stays private.

The project trained V2 and CircleNet on five xView3 development scenes. See the [V2 metadata](../sar/assets/model_metadata.json) for the training scene IDs. CircleNet uses the first-place architecture with an EfficientNet-B4 encoder. The model contains 19,557,918 parameters. Its stored tensor digest is independent of compression and Python serialization.

## Installing the classifiers

Setup retrieves the [original classifier source](sources.md) using the pinned Docker registry layer digest. The 3.46 GB compressed data layer is downloaded in resumable chunks and verified. Only ten named regular files are extracted. The program verifies all ten files and removes the temporary chunks. The ten models occupy about 1.71 GB. This procedure needs no Docker installation and never runs the image. It requires access to the public registry. A retry checks existing files first. A conflicting file stops setup.

For a separate local classifier directory, use the same directory layout and give both the diagnostic and the scene command the same model root. To restore the classifiers after installation, run the fetcher directly.

~~~bat
.venv\Scripts\python.exe -I tools\fetch_classifiers.py --models D:\models
sar.cmd doctor --models D:\models
~~~

The setup script pins a local CPython 3.9.25 Windows x64 build and creates a virtual environment. Python packages are locked under [requirements](../requirements/cuda-win39.lock). The program checks CUDA before requesting scene data. Inference uses full float inputs with mixed precision disabled. V2 and the classifiers disable TF32. CircleNet keeps the original TF32 settings. Tile batches contain one V2 tile, two CircleNet tiles or eight classifier chips. Check exact decisions on your own hardware with the [reference run](../benchmark/README.md#reference-run).
