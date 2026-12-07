"""Regression checks for the truncated public-download failure seen on this host."""
import sys
from pathlib import Path
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from http_ranges import read_range


class FakeResponse:
    def __init__(self, content_range, payload, status=206):
        self.headers = {"Content-Range": content_range}
        self.payload, self.status_code = payload, status
        self.url = "https://example.invalid/public-checkpoint"

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def iter_content(self, chunk_size):
        yield self.payload


class DownloadIntegrity(unittest.TestCase):
    @patch("http_ranges.session")
    def test_truncated_response_cannot_be_accepted_as_a_checkpoint_block(self, get_session):
        get_session.return_value.get.return_value = FakeResponse("bytes 0-9/100", b"short")
        with self.assertRaises(IOError):
            read_range("https://example.invalid/a", 0, 10, 100, attempts=1)

    @patch("http_ranges.session")
    def test_server_ignoring_range_is_rejected_before_reading_large_payload(self, get_session):
        get_session.return_value.get.return_value = FakeResponse("", b"body", status=200)
        with self.assertRaises(IOError):
            read_range("https://example.invalid/b", 0, 10, 100, attempts=1)

    @patch("http_ranges.session")
    def test_only_exact_requested_byte_range_is_returned(self, get_session):
        get_session.return_value.get.return_value = FakeResponse("bytes 10-13/100", b"data")
        self.assertEqual(read_range("https://example.invalid/c", 10, 4, 100), b"data")


if __name__ == "__main__":
    unittest.main()

