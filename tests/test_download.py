import io
import tarfile
from collections.abc import Iterator
from dataclasses import dataclass, field
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import numpy as np
import pytest

from pcbinspect.data.download import DownloadError, download, s3_etag, unpack

BODY = np.random.default_rng(0).bytes(3_000_000)
PART = 1_000_000


@dataclass
class Server:
    url: str = ""
    etag: str = ""
    cut_after: int | None = None  # drop the connection after this many bytes
    ranges: list[str | None] = field(default_factory=list)


class Handler(BaseHTTPRequestHandler):
    def __init__(self, state: Server, *args: object) -> None:
        self.state = state
        super().__init__(*args)

    def do_GET(self) -> None:
        wanted = self.headers.get("Range")
        self.state.ranges.append(wanted)
        same = self.headers.get("If-Range", "").strip('"') == self.state.etag
        start = int(wanted.split("=")[1].rstrip("-")) if wanted and same else 0
        body = BODY[start:]
        self.send_response(206 if start else 200)
        self.send_header("ETag", f'"{self.state.etag}"')
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body[: self.state.cut_after])

    def log_message(self, *args: object) -> None:
        pass


@pytest.fixture
def server(tmp_path: Path) -> Iterator[Server]:
    source = tmp_path / "source"
    source.write_bytes(BODY)
    state = Server(etag=s3_etag(source, PART))
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, state))
    state.url = f"http://127.0.0.1:{httpd.server_port}/x.tar"
    Thread(target=httpd.serve_forever, daemon=True).start()
    yield state
    httpd.shutdown()
    httpd.server_close()


@pytest.fixture(autouse=True)
def no_proxy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")


def test_resumes_after_a_dropped_connection(server: Server, tmp_path: Path) -> None:
    dest = tmp_path / "x.tar"
    server.cut_after = 1_200_000
    with pytest.raises(DownloadError, match="resume"):
        download(server.url, dest, len(BODY), server.etag, PART)
    kept = (tmp_path / "x.tar.part").stat().st_size
    assert 0 < kept < len(BODY)
    assert not dest.exists()

    server.cut_after = None
    download(server.url, dest, len(BODY), server.etag, PART)
    assert dest.read_bytes() == BODY
    assert server.ranges == [None, f"bytes={kept}-"]


def test_finished_file_is_not_fetched_again(server: Server, tmp_path: Path) -> None:
    for _ in range(2):
        download(server.url, tmp_path / "x.tar", len(BODY), server.etag, PART)
    assert len(server.ranges) == 1


def test_rejects_a_changed_remote_file(server: Server, tmp_path: Path) -> None:
    with pytest.raises(DownloadError, match="has changed"):
        download(server.url, tmp_path / "x.tar", len(BODY), "old-3", PART)


def test_rejects_corrupt_bytes_of_the_right_size(server: Server, tmp_path: Path) -> None:
    (tmp_path / "x.tar.part").write_bytes(b"\0" * len(BODY))
    with pytest.raises(DownloadError, match="Checksum"):
        download(server.url, tmp_path / "x.tar", len(BODY), server.etag, PART)
    assert not (tmp_path / "x.tar").exists()


def make_tar(path: Path, names: list[str]) -> Path:
    with tarfile.open(path, "w") as tar:
        for name in names:
            info = tarfile.TarInfo(name)
            info.size = 2
            tar.addfile(info, io.BytesIO(b"hi"))
    return path


def test_unpack_keeps_only_what_was_asked_for(tmp_path: Path) -> None:
    archive = make_tar(tmp_path / "a.tar", ["pcb1/a.txt", "candle/b.txt", "LICENSE"])
    assert unpack(archive, tmp_path / "out", ["pcb1", "LICENSE"]) == 2
    assert unpack(archive, tmp_path / "out", ["pcb1", "LICENSE"]) == 2  # from the marker
    assert (tmp_path / "out/pcb1/a.txt").exists()
    assert not (tmp_path / "out/candle").exists()


def test_unpack_refuses_to_escape_the_folder(tmp_path: Path) -> None:
    archive = make_tar(tmp_path / "a.tar", ["pcb1/../../evil.txt"])
    with pytest.raises(tarfile.FilterError):
        unpack(archive, tmp_path / "out", ["pcb1"])
    assert not (tmp_path / "evil.txt").exists()
