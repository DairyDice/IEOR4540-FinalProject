"""Seek a pinned official Hub archive using authenticated, bounded byte ranges."""
import io
import os
import time

import requests
from huggingface_hub import get_hf_file_metadata, hf_hub_url


class HubRanges(io.RawIOBase):
    def __init__(self, repo, revision, filename):
        self.url = hf_hub_url(repo, filename, repo_type="dataset", revision=revision)
        self.http = requests.Session()
        self.position = 0
        self.window = b""
        self.start = 0
        self.refresh()

    def refresh(self):
        # A signed delivery URL stays in memory. The bearer token only goes to the Hub.
        for attempt in range(7):
            try:
                meta = get_hf_file_metadata(self.url, token=True, timeout=30)
                self.delivery = meta.location
                self.size = meta.size
                if not self.size or self.delivery == self.url:
                    raise OSError("Missing archive delivery metadata")
                return
            except requests.RequestException as exc:
                self.backoff(exc, attempt)

    @staticmethod
    def backoff(exc, attempt):
        r = exc.response
        status = r.status_code if r is not None else None
        if attempt >= 6 or status not in (None, 429, 500, 502, 503, 504):
            raise exc
        delay = 310 if status == 429 else min(2**attempt, 30)
        if r is not None and r.headers.get("Retry-After","").isdigit():
            delay = max(delay, int(r.headers["Retry-After"]))
        time.sleep(delay)

    def retrieve(self, start, stop):
        for attempt in range(7):
            try:
                with self.http.get(self.delivery, headers={"Range":f"bytes={start}-{stop-1}",
                                   "Accept-Encoding":"identity"}, stream=True, timeout=(20,90)) as r:
                    if r.status_code == 403 and attempt == 0:
                        self.refresh()
                        continue
                    r.raise_for_status()
                    if r.status_code != 206 or r.headers.get("Content-Range") != f"bytes {start}-{stop-1}/{self.size}":
                        raise OSError("Server did not honor exact byte range")
                    data = r.content
                    if len(data) != stop-start:
                        raise OSError("Truncated archive range")
                    return data
            except requests.RequestException as exc:
                self.backoff(exc, attempt)

    def prefetch_member(self, info):
        # Directory entries give an upper bound for a local header plus compressed member.
        # Fetching these together lets zipfile check the header, decompress and verify CRC locally.
        start,stop = info.header_offset,info._end_offset
        if not (0 <= start < stop <= self.size) or stop-start > info.compress_size+140000:
            raise ValueError("Unexpected ZIP member extent")
        self.window = self.retrieve(start,stop)
        self.start = start

    def seek(self, offset, whence=os.SEEK_SET):
        base = {os.SEEK_SET:0,os.SEEK_CUR:self.position,os.SEEK_END:self.size}[whence]
        if base+offset < 0:
            raise OSError("Negative seek")
        self.position = base+offset
        return self.position

    def tell(self):
        return self.position

    def seekable(self):
        return True

    def read(self, size=-1):
        start = self.position
        stop = self.size if size < 0 else min(self.size,start+size)
        if stop <= start:
            return b""
        if self.start <= start and stop <= self.start+len(self.window):
            data = self.window[start-self.start:stop-self.start]
        else:
            data = self.retrieve(start,stop)
        self.position = stop
        return data

    def close(self):
        self.http.close()
        super().close()
