"""Read selected byte ranges from a publisher archive, without a bundled roster."""
import io
import os
import time
import requests


def get(session, url, *, headers=None):
    for attempt in range(5):
        try:
            response = session.get(url, headers=headers, timeout=(15, 60))
            if response.status_code == 429:
                time.sleep(int(response.headers.get("Retry-After", 65)))
                continue
            response.raise_for_status()
            return response
        except (requests.ConnectionError, requests.Timeout):
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)
    raise RuntimeError("publisher rate limit persisted; restart the resumable importer later")


class RangeZip(io.RawIOBase):
    """A seekable view for ZipFile. Cache the directory tail and one local member."""
    def __init__(self, session, entry):
        self.session = session
        self.url = entry["links"]["self"]
        self.size = entry["size"]
        self.offset = 0
        self.blocks = []

    def tell(self):
        return self.offset

    def seek(self, offset, whence=0):
        self.offset = (0, self.offset, self.size)[whence] + offset
        if self.offset < 0:
            raise OSError("invalid ZIP position")
        return self.offset

    def read(self, size=-1):
        begin = self.offset
        end = self.size if size < 0 else min(self.size, begin + size)
        if end <= begin:
            return b""
        for start, data in self.blocks:
            if start <= begin and end <= start + len(data):
                break
        else:
            # The first read is the end-of-directory record. Fetch the nearby index too.
            start = max(0, self.size - 384 * 1024) if begin > self.size - 1024 else begin
            stop = min(self.size, max(end, start + 80 * 1024))
            response = get(self.session, self.url, headers={
                "Range": f"bytes={start}-{stop - 1}", "Accept-Encoding": "identity"})
            if (response.status_code != 206 or response.headers.get("Content-Range")
                    != f"bytes {start}-{stop - 1}/{self.size}"):
                raise ValueError("publisher did not serve the requested ZIP range")
            data = response.content
            if len(data) != stop - start:
                raise ValueError("incomplete ZIP range")
            self.blocks = [(start, data), *self.blocks[:1]]
        self.offset = end
        return data[begin - start:end - start]
