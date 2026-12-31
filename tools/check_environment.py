"""Check the isolated package locations after running setup_windows.cmd."""

from pathlib import Path
import importlib
import site
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    prefix = (ROOT / ".venv").resolve()
    base = (ROOT / "_runtime/python").resolve()
    if (
        sys.version_info[:3] != (3, 9, 25)
        or site.ENABLE_USER_SITE
        or Path(sys.prefix).resolve() != prefix
        or Path(sys.base_prefix).resolve() != base
    ):
        raise RuntimeError("Expected the isolated Python environment from setup_windows.cmd")
    for name in (
        "torch",
        "torchvision",
        "timm",
        "numpy",
        "scipy",
        "rasterio",
        "pyogrio",
        "pyproj",
        "shapely",
        "PIL",
        "cv2",
        "omegaconf",
    ):
        package = importlib.import_module(name)
        if not Path(package.__file__).resolve().is_relative_to(prefix):
            raise RuntimeError("Unexpected package source for " + name)
    print("Independent local Python and package locations verified.")


if __name__ == "__main__":
    main()
