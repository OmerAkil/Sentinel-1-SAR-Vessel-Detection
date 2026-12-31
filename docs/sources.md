# Sources and acknowledgements

## Radar data and maps

The Adriatic example contains modified Copernicus Sentinel data (2020) from [xView3-SAR](https://iuu.xview.us/). The xView3 data agreement is included as [CDLA Permissive 2.0](CDLA.txt). Original scenes, signed links, AIS observations and reference annotation tables are excluded. Users obtain their own inputs.

The history reader uses the Microsoft Planetary Computer Sentinel-1 RTC collection. The geographic filter uses GSHHG 2.3.7, Natural Earth ports and the European Commission Joint Research Centre Global Surface Water maximum water extent layer. See the [data source list and checksums](../sar/assets/maps.json), [GSHHG notice](GSHHG_LICENSE.TXT), [LGPL](GSHHG_COPYING.LESSERv3) and [GPL](GSHHG_COPYINGv3). Only the geographic files needed for the input area are downloaded.

## Software and models

- [CircleNet source](https://github.com/DIUx-xView/xView3_first_place/tree/63a594601bf71a96909230d31097dca790b40ff2) by Eugene Khvedchenya. The [MIT notice](CIRCLENET_MIT.txt) covers the included upstream code.
- [PyTorch Toolbelt](https://github.com/BloodAxe/pytorch-toolbelt/tree/e52fbed6cca16151423c4ae396256308696dfc8f) by Eugene Khvedchenya. See the [MIT notice](PYTORCH_TOOLBELT_MIT.txt).
- The project trained its CircleNet detector using a [timm EfficientNet-B4 initialization](https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-weights/tf_efficientnet_b4_ns-d6313a46.pth). V2 is the project's point U-Net.
- [Third-place classifier source](https://github.com/DIUx-xView/xView3_third_place/tree/606ec58288e8ec051240c25fa11412bffcf933b0) by Tumenn. See the [MIT notice](CLASSIFIER_LICENSE.txt). The [fetcher](../tools/fetch_classifiers.py) retrieves the original ten model files from [sanxia04/heatmap](https://hub.docker.com/r/sanxia04/heatmap) by immutable layer digest. The repository contains no copy of that layer or those checkpoints.
- The Windows installer retrieves [CPython from python-build-standalone](https://github.com/astral-sh/python-build-standalone/releases/tag/20251031) and packages from their distribution hosts. It checks digests before installation.

The upstream notices apply to their respective components. No additional project-wide license is assigned in this staging snapshot.
