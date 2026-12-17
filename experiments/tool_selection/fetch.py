"""Stage the pinned full ToolBench mirror used by the supplemental protocols."""

import argparse
from pathlib import Path

from .toolbench_mirror import fetch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Data directory")
    args = parser.parse_args()
    fetch(args.root / "raw" / "toolbench")


if __name__ == "__main__":
    main()
