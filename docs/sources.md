# Sources and acknowledgements

## Radar data and maps

The Adriatic example contains modified Copernicus Sentinel data (2020) from [xView3-SAR](https://iuu.xview.us/). The xView3 data agreement is included as [CDLA Permissive 2.0](CDLA.txt). Original scenes, signed links, AIS observations and reference annotation tables are excluded. Users obtain their own inputs.

The history reader uses the Microsoft Planetary Computer Sentinel-1 RTC collection. The geographic filter uses GSHHG 2.3.7, Natural Earth ports and the European Commission Joint Research Centre Global Surface Water maximum water extent layer. See the [data source list and checksums](../sar/assets/maps.json), [GSHHG notice](GSHHG_LICENSE.TXT), [LGPL](GSHHG_COPYING.LESSERv3) and [GPL](GSHHG_COPYINGv3). Only the geographic files needed for the input area are downloaded.

## Software and models

- [CircleNet source](https://github.com/DIUx-xView/xView3_first_place/tree/63a594601bf71a96909230d31097dca790b40ff2) by Eugene Khvedchenya. The [MIT notice](CIRCLENET_MIT.txt) covers the included upstream code.
- [PyTorch Toolbelt](https://github.com/BloodAxe/pytorch-toolbelt/tree/e52fbed6cca16151423c4ae396256308696dfc8f) by Eugene Khvedchenya. See the [MIT notice](PYTORCH_TOOLBELT_MIT.txt).
- The project trained V2, a point U-Net, and fine-tuned CircleNet-B4 for vessel detection on xView3. The CircleNet encoder started from [timm EfficientNet-B4 Noisy Student weights](https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-weights/tf_efficientnet_b4_ns-d6313a46.pth). The [upstream model card](https://huggingface.co/timm/tf_efficientnet_b4.ns_jft_in1k) identifies [Apache 2.0](TIMM_APACHE_2.0.txt) as the license for that initialization. The [trained detector export](models.md#installing-circlenet) contains updated weights and a vessel detection head.
- [Third-place classifier source](https://github.com/DIUx-xView/xView3_third_place/tree/606ec58288e8ec051240c25fa11412bffcf933b0) by Tumenn. See the [MIT notice](CLASSIFIER_LICENSE.txt). The [fetcher](../tools/fetch_classifiers.py) retrieves the original ten model files from [sanxia04/heatmap](https://hub.docker.com/r/sanxia04/heatmap) by immutable layer digest. The repository contains no copy of that layer or those checkpoints.
- The Windows installer retrieves [CPython from python-build-standalone](https://github.com/astral-sh/python-build-standalone/releases/tag/20251031) and packages from their distribution hosts. It checks digests before installation.

The [additional third-party notices](THIRD_PARTY_NOTICES.txt) cover components credited in the included source. Each upstream notice applies to its respective material. The [project license](../README.md#license) covers only the rights OmerAkil grants in the original software, documentation and detector weights.
