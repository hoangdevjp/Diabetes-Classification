"""Tải dữ liệu thô CDC Diabetes Health Indicators (UCI dataset #891).

Thư mục ``data/raw/`` bị ``.gitignore`` nên mỗi thành viên phải tự tải dữ liệu.
Script này tải về ``data/raw/diabetes.csv`` rồi kiểm SHA-256 khớp giá trị đã
ghi trong ``docs/data_dictionary.md`` — bảo đảm cả nhóm dùng đúng một file.
File đã tồn tại và đúng hash thì bỏ qua, không tải lại.

Cách chạy (từ thư mục gốc project):
    python scripts/download_data.py            # tải nếu chưa có hoặc sai hash
    python scripts/download_data.py --force    # buộc tải lại

Sau khi tải xong, tái tạo bản sạch bằng:  python -m src.cleaning
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "experiment.yaml"

# Direct CSV mirror của UCI #891 (configs/experiment.yaml lưu trang giới thiệu + sha256 + path).
DATA_URL = "https://archive.ics.uci.edu/static/public/891/data.csv"


def _load_dataset_settings() -> tuple[Path, str]:
    """Read canonical raw path (anchored to ROOT) and expected SHA-256 from experiment.yaml."""
    with CONFIG_PATH.open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    dataset_cfg = cfg["dataset"]
    return ROOT / dataset_cfg["path"], str(dataset_cfg["sha256"]).lower()


RAW_PATH, EXPECTED_SHA256 = _load_dataset_settings()


def sha256_of(path: Path) -> str:
    """Tính SHA-256 theo khối 1 MB, tránh nạp toàn bộ file vào RAM."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, dest: Path, *, expected_sha256: str | None = None) -> str:
    """Tải về file tạm ``*.part``, kiểm SHA-256 trước rồi mới thay thế ``dest``.

    Giúp bảo toàn bản dữ liệu tốt hiện có nếu chạy ``--force`` mà nguồn tải lỗi
    hoặc sai checksum.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    try:
        digest = hashlib.sha256()
        with urllib.request.urlopen(url) as response, tmp.open("wb") as f:
            while chunk := response.read(1 << 20):
                digest.update(chunk)
                f.write(chunk)
        actual_sha = digest.hexdigest()
        if expected_sha256 is not None and actual_sha != expected_sha256.lower():
            raise ValueError(
                f"SHA-256 mismatch: actual={actual_sha}, expected={expected_sha256.lower()}"
            )
        tmp.replace(dest)
        return actual_sha
    finally:
        tmp.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Tải raw data UCI #891 và kiểm SHA-256.")
    parser.add_argument("--force", action="store_true",
                        help="tải lại kể cả khi file hiện tại đã đúng hash")
    args = parser.parse_args(argv)

    # File đã có và đúng hash -> không cần làm gì thêm.
    if RAW_PATH.exists() and not args.force:
        digest = sha256_of(RAW_PATH)
        if digest == EXPECTED_SHA256:
            print(f"OK: {RAW_PATH} đã tồn tại và đúng hash, bỏ qua tải.")
            return 0
        print(f"CẢNH BÁO: {RAW_PATH} tồn tại nhưng sai hash ({digest}) — tải lại.")

    print(f"Đang tải {DATA_URL} -> {RAW_PATH} ...")
    try:
        digest = download(DATA_URL, RAW_PATH, expected_sha256=EXPECTED_SHA256)
    except ValueError as exc:
        print(f"LỖI kiểm tra checksum: {exc}", file=sys.stderr)
        print("     File đích hiện có (nếu có) đã được giữ nguyên, không bị ghi đè. "
              "Báo lại phụ trách M02.", file=sys.stderr)
        return 1
    except Exception as exc:  # mất mạng, UCI chết, DNS lỗi...
        print(f"LỖI tải dữ liệu: {exc}", file=sys.stderr)
        return 1

    print(f"OK: đã tải và kiểm hash đúng ({digest[:16]}...).")
    print("Bước tiếp theo: chạy 'python -m src.cleaning' để tạo bản sạch.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
