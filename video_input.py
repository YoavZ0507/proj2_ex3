"""Resolve a local path or a direct HTTP video URL to a local video file."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
from urllib.request import urlopen


@contextmanager
def local_video(source: str) -> Iterator[Path]:
    if urlsplit(source).scheme not in {"http", "https"}:
        path = Path(source)
        if not path.is_file():
            raise ValueError(f"Video file does not exist: {path}")
        yield path
        return

    with TemporaryDirectory(prefix="angry-birds-video-") as directory:
        path = Path(directory) / "recording"
        with urlopen(source, timeout=30) as response:
            if response.headers.get_content_type() == "text/html":
                raise ValueError("The URL returned a web page. Supply a direct link to a video file.")
            with path.open("wb") as output:
                shutil.copyfileobj(response, output)
        if path.stat().st_size == 0:
            raise ValueError("The video URL returned an empty file.")
        yield path
