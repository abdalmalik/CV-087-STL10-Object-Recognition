"""Step 1: download, verify and extract STL-10 (binary version, ~2.6 GB).

Usage (PowerShell, from the project folder):
    python scripts/download_data.py                      # uses STL10_DATA_DIR or ./data
    python scripts/download_data.py --data-dir "D:\\stl10"  # anywhere outside OneDrive
    python scripts/download_data.py --verify-only        # just re-check the files

Safe to re-run: a finished download is skipped, an interrupted one resumes.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

try:  # use the source tree if the package was not installed with `pip install -e .`
    import stl10_bovw  # noqa: F401
except ImportError:
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "src"))

import argparse
import shutil
import sys

from stl10_bovw import data as D
from stl10_bovw.config import add_common_args, config_from_args
from stl10_bovw.utils import format_bytes, setup_logging


def print_summary(summary: dict) -> None:
    print("\nSTL-10 dataset verified:", summary["raw_dir"])
    for split, info in summary["splits"].items():
        print(f"  {split:10s} {info['n_images']:>7,} images")
        if "class_counts" in info:
            counts = ", ".join(f"{k}={v}" for k, v in info["class_counts"].items())
            print(f"             per class: {counts}")
    print(f"  folds      {len(summary['fold_sizes'])} x {summary['fold_sizes'][0]} training indices")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    parser.add_argument("--url", default=D.STL10_URL, help="archive URL (default: official STL-10 link)")
    parser.add_argument("--verify-only", action="store_true", help="only verify existing files")
    parser.add_argument("--skip-md5", action="store_true", help="skip the archive checksum (not recommended)")
    parser.add_argument("--delete-archive", action="store_true",
                        help="delete the 2.6 GB .tar.gz after a verified extraction")
    parser.add_argument("--force", action="store_true", help="re-extract even if the files verify")
    args = parser.parse_args()
    cfg = config_from_args(args)
    setup_logging(cfg.log_level)

    data_dir = cfg.data_dir
    raw_dir = D.raw_dir_for(data_dir)
    archive = D.archive_path_for(data_dir)
    print(f"Data folder: {data_dir}")
    if "onedrive" in str(data_dir).lower():
        print("WARNING: this folder is inside OneDrive, which will try to upload ~5.8 GB.\n"
              "         Consider: setx STL10_DATA_DIR \"C:\\Users\\<you>\\stl10_data\" (then open a new terminal).")

    if not args.force:
        try:
            summary = D.verify_dataset(raw_dir, official=True)
        except D.DatasetError as exc:
            if args.verify_only:
                print(f"ERROR: {exc}")
                return 1
        else:
            print_summary(summary)
            print("\nNothing to do: the dataset is already downloaded and verified.")
            return 0
    if args.verify_only:
        return 1

    # Disk-space check before writing gigabytes.
    data_dir.mkdir(parents=True, exist_ok=True)
    have_archive = archive.exists() and archive.stat().st_size == D.ARCHIVE_BYTES
    needed = D.EXTRACTED_BYTES + (0 if have_archive else D.ARCHIVE_BYTES) + 200 * 2**20
    free = shutil.disk_usage(data_dir).free
    print(f"Free disk space: {format_bytes(free)} (need about {format_bytes(needed)})")
    if free < needed:
        print("ERROR: not enough free disk space. Free some space or use --data-dir on another drive.")
        return 1

    D.download_file(args.url, archive, expected_bytes=D.ARCHIVE_BYTES)

    if not args.skip_md5:
        digest = D.file_md5(archive)
        if digest != D.ARCHIVE_MD5:
            print(f"ERROR: MD5 mismatch ({digest} != {D.ARCHIVE_MD5}). The archive is corrupt:\n"
                  f"       delete '{archive}' and run this script again.")
            return 1
        print(f"Archive MD5 OK ({digest})")

    print("Extracting (only the expected files are written) ...")
    D.safe_extract(archive, data_dir)
    summary = D.verify_dataset(raw_dir, official=True)
    print_summary(summary)

    if args.delete_archive:
        archive.unlink()
        print(f"Deleted the archive {archive}")
    print("\nDone. Next: python scripts/explore_data.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
