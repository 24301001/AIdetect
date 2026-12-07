"""Bounded, validated public HTTP byte-range requests for large research files."""
import re
import urllib.request
import requests
import threading

_LOCAL = threading.local()
_RESOLVED_URLS = {}


def session():
    if not hasattr(_LOCAL, "session"):
        _LOCAL.session = requests.Session()
    return _LOCAL.session


def read_range(url, start, count, expected_total=None, attempts=3):
    if count <= 0:
        return b""
    error = None
    for attempt in range(attempts):
        try:
            with session().get(_RESOLVED_URLS.get(url, url), headers={
                "User-Agent": "TinyJudge-E-range-reader", "Accept-Encoding": "identity",
                "Range": f"bytes={start}-{start + count - 1}"}, timeout=(20, 60), stream=True) as response:
                match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
                if response.status_code != 206 or not match:
                    raise IOError("HTTP Range unsupported; refusing a full-file fallback")
                actual_start, actual_end, total = map(int, match.groups())
                if actual_start != start or actual_end != start + count - 1:
                    raise IOError(f"unexpected Content-Range {match.group(0)}")
                if expected_total is not None and total != expected_total:
                    raise IOError("remote file size changed during download")
                data = b"".join(response.iter_content(chunk_size=65536))
                _RESOLVED_URLS[url] = response.url
            if len(data) != count:
                raise IOError(f"truncated HTTP range: expected {count}, received {len(data)}")
            return data
        except (OSError, ValueError, requests.RequestException) as exc:
            _RESOLVED_URLS.pop(url, None)
            error = exc
            print(f"Range {start}:{start+count} attempt {attempt+1}/{attempts}: {type(exc).__name__}", flush=True)
    raise IOError(f"range download failed after {attempts} attempts: {error}") from error


def remote_size(url):
    with session().head(url, headers={"Range": "bytes=0-0", "Accept-Encoding": "identity"},
                       allow_redirects=True, timeout=(20, 60)) as response:
        response.raise_for_status()
        content_range = response.headers.get("Content-Range", "")
        if "/" in content_range:
            return int(content_range.rsplit("/", 1)[1])
        return int(response.headers["Content-Length"])

