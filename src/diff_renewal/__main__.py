"""Allow running `python -m diff_renewal [--check]`."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
