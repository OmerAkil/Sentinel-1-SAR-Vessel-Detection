# Model availability and checks

The application requires two detectors and ten classifiers. There is no reduced inference mode. The model list and digests are recorded in [models.json](../sar/assets/models.json) and [circle.json](../sar/assets/circle.json).

| Model | Local source | Integrity check |
|---|---|---|
| V2 U-Net | sar/assets/model_weights.npz | File digest and a numerical test on a fixed tile |
| CircleNet-B4 | sar/assets/circlenet-b4.npz | Names, types, shapes and SHA-256 across all parameters and buffers |
| Ten ResNet-101 IBN classifiers | models/P89_tumen | Expected byte count and SHA-256 before loading each checkpoint |

**Staging status.** V2 is present. CircleNet requires the tensor-only export of the original epoch 10 run. This staging snapshot is incomplete until that file is included and its digest passes. A different epoch or a generic EfficientNet checkpoint cannot substitute for it. The original training checkpoint stays private.

The project trained V2 and CircleNet on five xView3 development scenes. See the [V2 metadata](../sar/assets/model_metadata.json) for the training scene IDs. CircleNet uses the first-place architecture with an EfficientNet-B4 encoder. The target model contains 19,557,918 model parameters. Its stored tensor digest is independent of compression and Python serialization.

Setup retrieves the [original classifier source](sources.md) using the pinned Docker registry layer digest. The 3.46 GB compressed data layer is downloaded in resumable chunks and verified. Only ten named regular files are extracted. The program verifies all ten files and removes the temporary chunks. The ten models occupy about 1.71 GB. This procedure needs no Docker installation and never runs the image. It requires access to the public registry. A retry checks existing files first. A conflicting file stops setup.

For a separate local classifier directory, use the same directory layout and give both the diagnostic and the scene command the same model root. To restore the classifiers after installation, run the fetcher directly.

~~~bat
.venv\Scripts\python.exe -I tools\fetch_classifiers.py --models D:\models
sar.cmd doctor --models D:\models
~~~

The setup script pins a local CPython 3.9.25 Windows x64 build and creates a virtual environment. Python packages are locked under [requirements](../requirements/cuda-win39.lock). The program checks CUDA before requesting scene data. Inference uses full float inputs with mixed precision disabled. V2 and the classifiers disable TF32. CircleNet keeps the original TF32 settings. Tile batches contain one V2 tile, two CircleNet tiles or eight classifier chips. Check exact decisions on your own hardware with the [reference run](../benchmark/README.md#reference-run).
