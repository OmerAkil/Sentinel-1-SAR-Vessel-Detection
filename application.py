"""Entrypoint for the isolated Windows environment."""

from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from sar.__main__ import main

    sys.exit(main())
