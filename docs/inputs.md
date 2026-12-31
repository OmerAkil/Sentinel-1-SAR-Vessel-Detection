# Inputs and outputs

## Source data

- Use an original xView3 archive containing one pair of VV_dB.tif and VH_dB.tif in a common directory. Supply `--scene-id` if the original ID is missing from the filename. For an external Sentinel-1A/B acquisition supply the exact product name without the .SAFE suffix using `--product`.
- Calibrated VV and VH GeoTIFFs must be single-band floating-point radar intensities with identical north-up 10 m UTM grids. Specify dB or linear power. Exclude missing data using a reliable NoData value. The common eligibility window is 101 × 101 valid samples. A tiny crop, a large inland footprint, insufficient coastal support or missing chip context can prevent processing.
- The optional `--safe product.SAFE --gpt "PATH_TO_GPT"` bridge uses the supplied [SNAP graph](../sar/assets/grd.xml) for dual-polarization IW GRD. This experimental path requires SNAP with the Microwave Toolbox, orbit files and DEM access. SNAP can independently fetch auxiliary files. This bridge has not undergone a raw-product test. A raw measurement TIFF, SLC or rendered preview cannot substitute for calibrated backscatter.
- The geographic filter uses GSHHG, Natural Earth ports and JRC surface-water extent tiles. Use `--maps PATH` for an existing cache. Online mode fetches the coastline, ports and only the necessary surface-water tiles. The [source list](../sar/assets/maps.json) pins the sizes and SHA-256 digests of all 504 maximum-extent tiles in the selected JRC collection. Availability of a tile does not guarantee suitable historical radar coverage. A scene beyond that collection requires a matching local tile on the 0.00025° grid. Required maps cannot be skipped.
- Radar history requires the exact current acquisition in VV and VH plus same-platform, same-track VH observations 12 and 24 days earlier. The online path searches Microsoft Planetary Computer for compatible RTC files and retrieves selected blocks from Azure. Thirteen public scenes have stored source metadata for disambiguation. Incomplete required evidence stops the run. The port currently targets S1A/B IW GRDH 1SDV acquisitions where all sources exist. External GeoTIFF and SAFE performance remains unverified.

If you have a current official xView3 public download list, keep the file outside the repository. This command downloads the specified archive, checks the official checksum and removes the temporary copy after use.

```bat
sar.cmd run --links D:\private\public.txt --scene-id 028df92a2e68b7bap --online --output runs\april
```

## Offline sources

For offline runs with a local archive or calibrated pair, replace `--online` with `--rtc PATH` and provide the complete local maps. Under the RTC directory, place a products.json object with arrays under keys "0", "12" and "24". Supply exactly one current product name and all relevant earlier product names for each date. Each product folder must contain measurement/iw-vh.rtc.tiff. The current folder also needs measurement/iw-vv.rtc.tiff. Use 10 m UTM single-band float32 RTC linear power on the matching source grids with 512 × 512 tiles and NoData −32768.

## Files and troubleshooting

| File | Contents |
|---|---|
| map.html | Interactive VV radar overview with candidate filters and search |
| inventory.csv | Retained candidate IDs, detector ranks, votes and positions |
| reports.geojson | WGS 84 point layer, longitude first |
| proposals.csv | Every paired and single-detector proposal, including rejected cases |
| votes.csv | Ten probabilities for the single-detector locations eligible for voting |
| registration.npz | Locations, radar measurements and registration offsets |
| run.json | Device, source grid, model and coverage checks, counts, timings and output digests |

Use a new output directory each time. Coordinates use pixel centres and zero-based image indices. Inference requires CUDA even if local history and maps are available. The application streams the input archive and uses temporary disk files. Existing scene archives and geographic caches are retained. A failed run can require fresh downloads. A 403 from the native archive host can indicate an expired download list.


### Troubleshooting setup

- Run setup again after an interrupted download. The installer keeps incomplete PyTorch transfers and completed classifier chunks, and discards the large temporary files after successful verification.
- If a checksum fails for an existing model or map, move the named file aside and retry. Preserve the original files for diagnosis.
- If the GPU diagnostic fails, check that the card and driver support the pinned CUDA build. Newer GPUs can be incompatible with an older PyTorch build. The diagnostic runs a real forward pass for each network.
- Use a short path when extracting the source on Windows. The runtime, virtual environment, models and map cache stay under the repository by default. The installer does not require administrator privileges or a global Python installation.
- Keep the source tree and the model directory together. After moving an installation, rebuild the local environment from a fresh extraction. Keep source data and saved runs separately.
