"""Read the RTC metadata snapshot. No public pixels, keys, labels or signed URLs."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OFFSETS = (0, 12, 24)


def index():
    with (ROOT / "xview3_index.csv").open() as f:
        return list(csv.DictReader(f))
