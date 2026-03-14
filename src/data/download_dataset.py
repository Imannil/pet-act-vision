"""
Dataset download placeholder.

PetActVision expects your dataset to be organized as:
  data/raw/<activity_class>/*.mp4

If you later decide on a public dataset source, implement the download logic here.
"""

from __future__ import annotations

import argparse


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", default="data/raw")
    args = ap.parse_args()
    raise SystemExit(
        "No automatic dataset downloader configured. "
        "Please place videos under: data/raw/<class>/*.mp4\n"
        f"Target: {args.output_dir}"
    )


if __name__ == "__main__":
    main()

