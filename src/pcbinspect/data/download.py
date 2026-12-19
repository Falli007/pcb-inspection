"""Resumable, verified download and safe unpacking of the dataset."""

import hashlib
import shutil
import tarfile
from collections.abc import Collection
from pathlib import Path, PurePosixPath

import requests

CHUNK = 1 << 20


class DownloadError(RuntimeError):
    """The remote file is missing, has changed, or did not arrive intact."""


def s3_etag(path: Path, part_bytes: int) -> str:
    """Rebuild the ETag that S3 gives a multipart upload: an MD5 of the part MD5s."""
    digests = []
    with path.open("rb") as f:
        while part := f.read(part_bytes):
            digests.append(hashlib.md5(part, usedforsecurity=False).digest())
    joined = hashlib.md5(b"".join(digests), usedforsecurity=False).hexdigest()
    return f"{joined}-{len(digests)}"


def download(url: str, dest: Path, size_bytes: int, etag: str, part_bytes: int) -> Path:
    """Fetch `url` to `dest`, continuing from a previous `.part` file if there is one.

    `dest` only ever appears after both the size and the checksum have been confirmed.
    """
    if dest.exists():
        if dest.stat().st_size == size_bytes:
            return dest
        raise DownloadError(f"{dest} has the wrong size. Move it away and run again.")

    dest.parent.mkdir(parents=True, exist_ok=True)
    # Bytes collect in a .part file, so an interrupted run can be told from a finished one.
    part = dest.with_name(dest.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    if have > size_bytes:
        raise DownloadError(f"{part} is larger than expected. Move it away and run again.")

    if have < size_bytes:
        # If-Range makes the server resend the whole file if it changed since we started.
        headers = {"Range": f"bytes={have}-", "If-Range": f'"{etag}"'} if have else {}
        with requests.get(url, headers=headers, stream=True, timeout=60) as resp:
            if not resp.ok:
                raise DownloadError(f"{url} returned HTTP {resp.status_code}")
            remote = resp.headers.get("ETag", "").strip('"')
            if remote and remote != etag:
                raise DownloadError(f"The remote file has changed: ETag is {remote}, not {etag}")
            # 206 means the server honoured the range. A 200 is the whole file, so start again.
            resumed = resp.status_code == requests.codes.partial_content
            with part.open("ab" if resumed else "wb") as f:
                shutil.copyfileobj(_Body(resp), f, CHUNK)

    # Check before renaming. Nothing downstream ever sees an incomplete or corrupt archive.
    got = part.stat().st_size
    if got != size_bytes:
        raise DownloadError(f"Have {got} of {size_bytes} bytes. Run again to resume.")
    actual = s3_etag(part, part_bytes)
    if actual != etag:
        raise DownloadError(f"Checksum is {actual}, expected {etag}. Move {part} away and retry.")
    part.rename(dest)
    return dest


class _Body:
    """File-like view of a response, so that a dropped connection keeps what arrived."""

    def __init__(self, resp: requests.Response) -> None:
        self._chunks = resp.iter_content(CHUNK)

    def read(self, _size: int = -1) -> bytes:
        try:
            return next(self._chunks, b"")
        except requests.RequestException:
            return b""  # the size check afterwards reports the shortfall


def unpack(archive: Path, dest: Path, keep: Collection[str]) -> int:
    """Extract only the named top-level entries and return the number of files.

    The stdlib "data" filter rejects absolute paths, parent traversal, escaping links
    and device nodes. A marker file is written last, so a partial unpack is repeated.
    """
    # Record what was unpacked, so changing the list of folders triggers a fresh unpack.
    marker = dest / ".unpacked"
    stamp = f"{archive.name} {' '.join(sorted(keep))}"
    if marker.exists() and marker.read_text().splitlines()[0] == stamp:
        return int(marker.read_text().splitlines()[1])

    dest.mkdir(parents=True, exist_ok=True)
    count = 0
    with tarfile.open(archive) as tar:
        for member in tar:
            parts = PurePosixPath(member.name).parts
            if not parts or parts[0] not in keep:
                continue
            tar.extract(member, dest, filter="data")
            count += member.isfile()
    marker.write_text(f"{stamp}\n{count}\n")
    return count
