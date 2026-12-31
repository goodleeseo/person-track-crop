"""Entry point: python -m person_track_crop [--fancam] ... (see --help)."""
import sys

from .core import main

if __name__ == "__main__":
    sys.exit(main())
