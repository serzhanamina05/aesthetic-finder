"""Configuration entry point for the offline pipeline scaffold."""

import argparse
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = REPO_ROOT / "data" / "raw"
PUBLIC_DIR = REPO_ROOT / "web" / "public" / "data"
DATASET = "zhang0jhon/Aesthetic-4K"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--show-config", action="store_true", help="Print the intended inputs and outputs.")
    args = parser.parse_args()
    if not args.show_config:
        parser.error("Use --show-config to inspect the scaffold configuration.")
    print(json.dumps({"dataset": DATASET, "raw_dir": str(RAW_DIR), "public_dir": str(PUBLIC_DIR)}, indent=2))


if __name__ == "__main__":
    main()
