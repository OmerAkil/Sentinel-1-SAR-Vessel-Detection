# Sentinel-1 SAR vessel detection

This Windows application turns a Sentinel-1 VV/VH scene into **vessel candidates for review**. Open the interactive radar map, load the point layer in GIS, or trace each candidate back to the detectors and filters that selected it.

**Requirements** · NVIDIA GPU · Dual-polarization Sentinel-1A/B IW GRDH · Same-orbit radar history

The program operates without AIS or reference annotations.

> **Release candidate.** The Windows installation check is pending. While v0.1.0 is a private draft, repository maintainers can [install the verified model manually](docs/models.md). Automatic model download requires a published release.

![Northern Adriatic radar example with candidates grouped by detector support](docs/adriatic.png)

## Run on Windows

Use a 64-bit Windows PC with an NVIDIA driver that supports the pinned PyTorch 1.10.0 CUDA 11.3 build. The reference machine had a GeForce RTX 3060 with 12 GiB of VRAM. Check a different GPU with the diagnostic below. Allow roughly 47 GiB of free disk space for installation and one typical full scene. Very large scenes can require more.

### 1. Install once

Open Command Prompt in a short, writable repository path, for example `D:\sar`. The installer uses Windows curl, PowerShell and tar. It creates its own Python environment, checks the CircleNet release file, installs pinned dependencies and retrieves ten classifiers from the original public model source. Allow approximately 6.4 GB of installation downloads. You can rerun setup after an interrupted transfer.

~~~bat
setup_windows.cmd
sar.cmd doctor
~~~

The diagnostic runs all twelve networks on the GPU. The pinned Python 3.9 and PyTorch releases are legacy dependencies. Keep the environment isolated and process trusted inputs. See [runtime and model details](docs/models.md).

### 2. Process a scene

For a downloaded xView3 public archive, keep the original scene ID in the filename. This is the reference scene from 1 April 2020.

~~~bat
sar.cmd run --archive D:\scenes\028df92a2e68b7bap.tar.gz --online --output runs\adriatic
~~~

For an acquisition outside xView3, start with two aligned, calibrated Sigma0 GeoTIFFs on the native 10 m UTM grid. Replace PRODUCT_ID with the complete Sentinel-1 product name without the .SAFE suffix. Use `--units power` for linear power.

~~~bat
sar.cmd run --vv D:\scenes\VV.tif --vh D:\scenes\VH.tif --units db --product PRODUCT_ID --online --output runs\new_scene
~~~

Online mode downloads the maps it needs and requests selected blocks of terrain-corrected radar data from the current pass and 12 and 24 days earlier. The requests can reveal the acquisition and approximate candidate areas. Missing coverage can stop a run. The [input guide](docs/inputs.md) explains local history, alternative sources, and the experimental SNAP bridge. The external GeoTIFF and raw SAFE paths still need full-scene validation.

### 3. Inspect the output

Open **map.html** in the chosen output folder. Use **reports.geojson** for WGS 84 points and **inventory.csv** for candidate IDs, detector ranks, votes and pixel positions. **proposals.csv** also records rejected locations. Choose a fresh output folder for each run.

## How selection works

1. V2 U-Net and CircleNet-B4 scan both polarizations. A candidate centre needs a valid 101 × 101 pixel neighborhood in both channels.
2. Model C uses shorelines, rivers, ports and surface-water evidence to screen inland clutter. The program aligns radar history to measure the background around potential targets.
3. The program pairs mutually nearest detector responses within 50 m and preserves single-detector proposals. Two frozen scoring rules determine which proposals pass selection.
4. Selected pairs proceed to the inventory. Selected single responses need a positive vote from at least one of ten classifiers and must also pass a local radar contrast test.

## Results and limitations

The original research pipeline was evaluated on **137 of 150 xView3 public scenes**. These pooled scores measure vessel location matches under the [project evaluation protocol](benchmark/README.md). Four scenes were excluded for acquisition overlap and nine for radar history issues.

| Stage | Reports | Vessel matches | Recall | Precision | F1 |
|---|---:|---:|---:|---:|---:|
| Combined proposals | 654,440 | 21,986 | 90.04% | 3.40% | 6.56% |
| Selection | 190,563 | 19,859 | 81.33% | 10.78% | 19.04% |
| Classifier votes | 186,747 | 19,793 | 81.06% | 10.97% | 19.33% |
| Local contrast | 148,504 | 19,379 | 79.36% | 13.60% | 23.22% |

The final stage matched 19,379 of 24,419 eligible vessel annotations. Precision uses 142,496 scored reports after setting aside 6,008 low-confidence matches. Of the scored reports, 6,039 matched explicit non-vessels and 117,078 were unmatched. Both count as false positives in this evaluation. Unmatched candidates can include clutter, duplicate responses or unannotated vessels. Review workload is high. The system makes no identity or dark-vessel determination.

## Reproduce a check

A GPU run with the original model files and an existing lab environment reproduced all 1,591 reference locations in order on the Adriatic scene in 19 min 19 s. The [single-scene check](benchmark/README.md#reference-run) compares 18 fields. This checks software consistency on one known scene. The 137-scene evaluation above belongs to the research pipeline.

~~~bat
.venv\Scripts\python.exe -I benchmark\verify_reference.py runs\adriatic
.venv\Scripts\python.exe -I benchmark\summary.py
~~~

See the [model guide](docs/models.md), [input and output guide](docs/inputs.md) and [source acknowledgements](docs/sources.md).
