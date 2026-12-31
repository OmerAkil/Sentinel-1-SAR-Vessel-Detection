# Sentinel-1 SAR vessel detection

Find vessel candidates in dual-polarization Sentinel-1 imagery on a Windows PC with an NVIDIA GPU. The pipeline combines two radar detectors with geographic filtering, radar history and ten classifiers. It exports an interactive map, a GIS point layer and a table showing why each candidate was kept or rejected.

[Download v0.1.0](https://github.com/OmerAkil/Sentinel-1-SAR-Vessel-Detection/archive/refs/tags/v0.1.0.zip) · [Input guide](docs/inputs.md) · [Evaluation](benchmark/README.md) · [Model files](docs/models.md) · [MIT license](#license)

![Northern Adriatic radar example with candidates grouped by detector support](docs/adriatic.png)

The map shows 1,591 candidate locations from a single acquisition. Each point needs review. Multiple points may belong to one vessel. The application uses no AIS or reference annotations and makes no identity or dark-vessel determination.

## Run on Windows

Use a 64-bit Windows PC with an NVIDIA driver that supports the pinned PyTorch 1.10.0 CUDA 11.3 build. The reference machine had a GeForce RTX 3060 with 12 GiB of VRAM. Check a different GPU with the diagnostic below. Allow roughly 47 GiB of free disk space for installation and one typical full scene. Very large scenes can require more.

### 1. Install once

Extract the source ZIP or clone the repository. Open Command Prompt in the folder containing `setup_windows.cmd`. Use a short, writable path such as `D:\sar`. The installer uses Windows curl, PowerShell and tar. It creates its own Python environment, downloads and verifies the CircleNet release file, installs pinned dependencies and retrieves ten classifiers from the original public model source. Allow approximately 6.4 GB of installation downloads. You can rerun setup after an interrupted transfer.

~~~bat
setup_windows.cmd
sar.cmd doctor
~~~

The diagnostic runs all twelve networks on the GPU. The pinned Python 3.9 and PyTorch releases are legacy dependencies. Keep the environment isolated and process trusted inputs. See [runtime and model details](docs/models.md).

### 2. Process a scene

Supply an original [xView3](https://iuu.xview.us/) public archive or a calibrated Sentinel-1A/B IW GRDH pair. The reference example uses a northern Adriatic archive from 1 April 2020. Keep the scene ID in the archive filename.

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

The final stage matched 19,379 of 24,419 eligible vessel annotations. Precision uses 142,496 scored reports after setting aside 6,008 low-confidence matches. Of the scored reports, 6,039 matched explicit non-vessels and 117,078 were unmatched. Both count as false positives in this evaluation. Unmatched candidates can include clutter, duplicate responses or unannotated vessels. Review workload is high.

## Reproduce the reference run

On an RTX 3060, a [fresh Windows installation](benchmark/clean_install.json) took **11 min 20 s**. Processing the reference scene took **19 min 16 s** including data retrieval. All 18 checks passed, including the order and pixel coordinates of all 1,591 candidates. The test used the verified CircleNet file already on disk.

Run the first command after processing the reference archive. The second command recomputes the published metrics from the bundled counts without downloading scenes.

~~~bat
.venv\Scripts\python.exe -I benchmark\verify_reference.py runs\adriatic
.venv\Scripts\python.exe -I benchmark\summary.py
~~~

The [reference check](benchmark/README.md#reference-run) tests reproducibility on one known scene. The 137-scene scores come from the frozen research pipeline. See [sources and acknowledgements](docs/sources.md).

## License

OmerAkil licenses the original code and documentation under the [MIT License](LICENSE). The same grant covers OmerAkil’s rights in the trained [V2 U-Net and CircleNet-B4 weights](docs/models.md#detector-licenses). It applies to [v0.1.0](https://github.com/OmerAkil/Sentinel-1-SAR-Vessel-Detection/releases/tag/v0.1.0), including the separately distributed CircleNet file.

Third-party code, pretrained components, the ten downloaded classifiers, imagery and map data retain their [respective terms](docs/sources.md). The original v0.1.0 archive predates this notice. [Download the source with the license and notices](https://github.com/OmerAkil/Sentinel-1-SAR-Vessel-Detection/archive/refs/heads/main.zip) or keep a copy of the linked terms with that archive.
