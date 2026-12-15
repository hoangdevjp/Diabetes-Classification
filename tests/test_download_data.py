"""Unit tests for atomic checksum-verified downloads in scripts/download_data.py."""

from __future__ import annotations

import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import download_data


class _FakeResponse(io.BytesIO):
    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


class TestDownloadDataIntegrity(unittest.TestCase):
    def test_force_download_with_bad_checksum_preserves_existing_good_file(self) -> None:
        good_bytes = b"valid_csv_payload_v1"
        good_sha = hashlib.sha256(good_bytes).hexdigest()
        bad_bytes = b"<html>502 Bad Gateway</html>"

        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "diabetes.csv"
            dest.write_bytes(good_bytes)
            part = dest.with_name(dest.name + ".part")

            with (
                patch.object(download_data, "RAW_PATH", dest),
                patch.object(download_data, "EXPECTED_SHA256", good_sha),
                patch.object(download_data.urllib.request, "urlopen", return_value=_FakeResponse(bad_bytes)),
            ):
                rc = download_data.main(["--force"])

            self.assertEqual(rc, 1)
            self.assertEqual(dest.read_bytes(), good_bytes)
            self.assertFalse(part.exists())

    def test_force_download_with_matching_checksum_replaces_file(self) -> None:
        old_bytes = b"stale_payload"
        new_bytes = b"fresh_valid_csv_payload"
        new_sha = hashlib.sha256(new_bytes).hexdigest()

        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "diabetes.csv"
            dest.write_bytes(old_bytes)

            with (
                patch.object(download_data, "RAW_PATH", dest),
                patch.object(download_data, "EXPECTED_SHA256", new_sha),
                patch.object(download_data.urllib.request, "urlopen", return_value=_FakeResponse(new_bytes)),
            ):
                rc = download_data.main(["--force"])

            self.assertEqual(rc, 0)
            self.assertEqual(dest.read_bytes(), new_bytes)


if __name__ == "__main__":
    unittest.main()
