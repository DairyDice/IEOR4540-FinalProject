import io
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile

try:
    from scripts.hub_ranges import HubRanges
except ImportError:
    HubRanges = None


@unittest.skipIf(HubRanges is None, "optional Hugging Face importer")
class RangeReader(unittest.TestCase):
    def test_selected_member_and_full_response_refusal(self):
        raw = io.BytesIO()
        with ZipFile(raw,"w") as z:
            z.writestr("unused",b"_"*9000)
            z.writestr("wanted",b"content")
        data = raw.getvalue()
        with patch("scripts.hub_ranges.get_hf_file_metadata",return_value=Mock(size=len(data),location="https://example.invalid/file")):
            with HubRanges("example/dataset","mock","a.zip") as f:
                requests = []
                def get(url,headers,stream,timeout):
                    a,b = map(int,headers["Range"][6:].split("-"))
                    requests.append((a,b))
                    response = unittest.mock.MagicMock()
                    response.__enter__.return_value = response
                    response.status_code = 206
                    response.headers = {"Content-Range":f"bytes {a}-{b}/{len(data)}"}
                    response.content = data[a:b+1]
                    return response
                with patch.object(f.http,"get",side_effect=get):
                    with ZipFile(f) as z:
                        f.prefetch_member(z.getinfo("wanted"))
                        before=len(requests)
                        self.assertEqual(z.read("wanted"),b"content")
                        self.assertEqual(len(requests),before)
                self.assertTrue(all(a>=9000 for a,b in requests))
                full=unittest.mock.MagicMock()
                full.__enter__.return_value=full
                full.status_code=200
                with patch.object(f.http,"get",return_value=full), self.assertRaises(OSError):
                    f.retrieve(10,12)
