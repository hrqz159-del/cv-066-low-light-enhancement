"""Download and verify the LOL dataset eval15 split (15 low/high image pairs).

Uses HTTP Range requests to extract ONLY ``eval15/low/*`` and ``eval15/high/*``
from the HuggingFace mirror of ``lol_dataset.zip`` (avoiding downloading the
full ~347 MB archive that also contains ``our485``). The resulting local data
directory is ~10-15 MB, well under the 50 MB guideline.

Dataset reference:
    Wei et al., "Deep Retinex Decomposition for Low-Light Enhancement", BMVC 2018
    Project page: https://daooshee.github.io/BMVC2018website/
    Mirror: https://huggingface.co/datasets/geekyrakshit/LoL-Dataset
"""

from __future__ import annotations

import argparse
import io
import random
import sys
import zipfile
from pathlib import Path
from typing import Dict, List

import numpy as np

import requests

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

DATASET_ZIP_URL = (
    "https://huggingface.co/datasets/geekyrakshit/LoL-Dataset/resolve/main/lol_dataset.zip"
)
EXPECTED_PAIRS = 15
MAX_DATASET_MB = 50.0
VALID_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(__file__).resolve().parent
EVAL15_DIR = DATA_DIR / "eval15"
LOW_DIR = EVAL15_DIR / "low"
HIGH_DIR = EVAL15_DIR / "high"


class _HTTPRangeFile(io.RawIOBase):
    """Seekable read-only file-like object backed by HTTP Range requests."""

    def __init__(self, url: str, user_agent: str = "cv-066-lol-downloader/1.0") -> None:
        self._session = requests.Session()
        self._session.headers.update({"User-Agent": user_agent})
        # Resolve redirect once so all Range requests hit the final CDN URL.
        resp = self._session.head(url, allow_redirects=True, timeout=30)
        resp.raise_for_status()
        self.url = resp.url
        length_header = resp.headers.get("Content-Length")
        if length_header is not None and int(length_header) > 10000:
            self.size = int(length_header)
        else:
            range_resp = self._session.get(
                self.url, headers={"Range": "bytes=0-0"}, timeout=30
            )
            range_resp.raise_for_status()
            cr = range_resp.headers.get("Content-Range", "")
            self.size = int(cr.split("/")[-1])
        self.pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            new_pos = offset
        elif whence == io.SEEK_CUR:
            new_pos = self.pos + offset
        elif whence == io.SEEK_END:
            new_pos = self.size + offset
        else:
            raise ValueError(f"Unsupported whence: {whence}")
        if new_pos < 0:
            raise ValueError("Negative seek position")
        self.pos = new_pos
        return self.pos

    def read(self, size: int = -1) -> bytes:
        if self.pos >= self.size:
            return b""
        if size is None or size < 0:
            end = self.size - 1
        elif size == 0:
            return b""
        else:
            end = min(self.pos + size - 1, self.size - 1)
        resp = self._session.get(
            self.url, headers={"Range": f"bytes={self.pos}-{end}"}, timeout=60
        )
        if resp.status_code not in (200, 206):
            resp.raise_for_status()
        data = resp.content
        self.pos += len(data)
        return data

    def readinto(self, b) -> int:
        data = self.read(len(b))
        n = len(data)
        b[:n] = data
        return n

    def close(self) -> None:
        self._session.close()
        super().close()


def _extract_eval15_from_remote_zip(url: str) -> int:
    """Stream only eval15/low/* and eval15/high/* from the remote zip archive."""
    LOW_DIR.mkdir(parents=True, exist_ok=True)
    HIGH_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[download_data] Connecting to mirror:\n  {url}")
    raw_file = _HTTPRangeFile(url)
    buf = io.BufferedReader(raw_file, buffer_size=512 * 1024)
    print(f"[download_data] Remote archive size: {raw_file.size / (1024 * 1024):.1f} MB (reading eval15 only)")

    extracted = 0
    try:
        with zipfile.ZipFile(buf, "r") as zf:
            members = [
                info
                for info in zf.infolist()
                if not info.is_dir()
                and "eval15/" in info.filename.replace("\\", "/")
                and Path(info.filename).suffix.lower() in VALID_EXTS
                and "__MACOSX" not in info.filename
            ]
            members.sort(key=lambda m: m.filename)
            if not members:
                raise RuntimeError("No eval15 image files found inside remote zip archive.")

            for info in members:
                norm = info.filename.replace("\\", "/")
                parts = norm.split("/")
                # Locate the directory right after 'eval15' ('low' or 'high').
                idx = parts.index("eval15")
                if idx + 2 >= len(parts):
                    continue
                subset = parts[idx + 1].lower()
                filename = parts[-1]
                if subset not in {"low", "high"}:
                    continue
                target = (LOW_DIR if subset == "low" else HIGH_DIR) / filename
                data = zf.read(info)
                target.write_bytes(data)
                extracted += 1
                print(f"  [{extracted:02d}] Extracted eval15/{subset}/{filename} ({len(data) / 1024:.1f} KB)")
    finally:
        raw_file.close()

    return extracted


def _list_images(directory: Path) -> Dict[str, Path]:
    if not directory.is_dir():
        return {}
    return {
        p.name: p
        for p in sorted(directory.iterdir())
        if p.is_file() and p.suffix.lower() in VALID_EXTS
    }


def verify_eval15() -> dict:
    """Verify that eval15 has exactly 15 valid, readable, matched low/high pairs."""
    low_files = _list_images(LOW_DIR)
    high_files = _list_images(HIGH_DIR)

    if len(low_files) != EXPECTED_PAIRS or len(high_files) != EXPECTED_PAIRS:
        raise RuntimeError(
            f"Expected {EXPECTED_PAIRS} low and {EXPECTED_PAIRS} high images, "
            f"found {len(low_files)} low and {len(high_files)} high."
        )
    if set(low_files.keys()) != set(high_files.keys()):
        missing_high = sorted(set(low_files.keys()) - set(high_files.keys()))
        missing_low = sorted(set(high_files.keys()) - set(low_files.keys()))
        raise RuntimeError(
            f"Mismatched filenames. Missing in high: {missing_high}; missing in low: {missing_low}"
        )

    import cv2  # Imported lazily so metadata checks stay fast.

    total_bytes = 0
    shapes: List[tuple] = []
    for name in sorted(low_files.keys()):
        lp, hp = low_files[name], high_files[name]
        total_bytes += lp.stat().st_size + hp.stat().st_size
        l_img = cv2.imread(str(lp), cv2.IMREAD_COLOR)
        h_img = cv2.imread(str(hp), cv2.IMREAD_COLOR)
        if l_img is None or h_img is None:
            raise RuntimeError(f"Corrupted or unreadable image pair: {name}")
        if l_img.shape != h_img.shape:
            raise RuntimeError(
                f"Shape mismatch for {name}: low={l_img.shape}, high={h_img.shape}"
            )
        shapes.append(l_img.shape)

    total_mb = total_bytes / (1024 * 1024)
    if total_mb >= MAX_DATASET_MB:
        raise RuntimeError(
            f"Dataset size {total_mb:.2f} MB exceeds the {MAX_DATASET_MB:.0f} MB limit."
        )

    unique_shapes = sorted({f"{s[1]}x{s[0]}" for s in shapes})
    return {
        "pairs": len(low_files),
        "total_mb": total_mb,
        "resolutions": unique_shapes,
        "files": sorted(low_files.keys()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Download & verify LOL eval15 dataset.")
    parser.add_argument(
        "--force", action="store_true", help="Re-download even if eval15 is already present."
    )
    parser.add_argument(
        "--url", default=DATASET_ZIP_URL, help="Mirror URL for lol_dataset.zip."
    )
    args = parser.parse_args()

    if not args.force and LOW_DIR.is_dir() and HIGH_DIR.is_dir():
        try:
            summary = verify_eval15()
            print(
                f"[download_data] Verified existing LOL eval15 dataset: "
                f"{summary['pairs']} pairs, {summary['total_mb']:.2f} MB, "
                f"resolutions={summary['resolutions']}"
            )
            return 0
        except Exception as exc:
            print(f"[download_data] Existing dataset incomplete ({exc}); re-downloading...")

    try:
        count = _extract_eval15_from_remote_zip(args.url)
        print(f"[download_data] Extracted {count} files total.")
        summary = verify_eval15()
        print(
            f"[download_data] SUCCESS: Verified {summary['pairs']} paired images "
            f"in {EVAL15_DIR.relative_to(ROOT_DIR)} ({summary['total_mb']:.2f} MB, "
            f"resolutions={summary['resolutions']})."
        )
        return 0
    except Exception as exc:
        print(f"[download_data] ERROR ({type(exc).__name__}): {exc}", file=sys.stderr)
        print(
            "[download_data] Fallback: download lol_dataset.zip manually from "
            "https://daooshee.github.io/BMVC2018website/ and place eval15/low "
            "and eval15/high under data/eval15/.",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
