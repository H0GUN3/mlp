import io
import unittest
from unittest.mock import patch
import zipfile

from fetch_unit import RangeReader


class Response(io.BytesIO):
    status = 206

    def __init__(self, data, start, end, total):
        super().__init__(data)
        self.headers = {"Content-Range": f"bytes {start}-{end}/{total}"}


class RangeTests(unittest.TestCase):
    def test_zip_entry_and_crc_via_ranges(self):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("data/CalIt2.csv", "cols,data\nx,1\n")
        data = buffer.getvalue()

        def request(req, timeout):
            start, end = map(int, req.get_header("Range").removeprefix("bytes=").split("-"))
            return Response(data[start:end + 1], start, end, len(data))

        with patch("urllib.request.urlopen", request):
            reader = RangeReader()
            with zipfile.ZipFile(reader) as archive:
                self.assertEqual(archive.read("data/CalIt2.csv"), b"cols,data\nx,1\n")
            with self.assertRaises(ValueError):
                reader._range(0, 5 * 1024**2)

    def test_server_ignoring_range_is_rejected(self):
        response = Response(b"whole archive", 0, 12, 13)
        response.status = 200
        with patch("urllib.request.urlopen", return_value=response):
            with self.assertRaisesRegex(ValueError, "honor"):
                RangeReader()


if __name__ == "__main__":
    unittest.main(verbosity=2)
