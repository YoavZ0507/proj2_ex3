"""Read extracted frames and report launch times in the original video."""

import argparse
from collections.abc import Callable, Iterator
import csv
import json
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar

from launch_detection import SlingshotState, detect_launches
from slingshot_classifier import OpenCVBirdLocator, SlingshotClassifier

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

Frame = TypeVar("Frame")


def read_manifest(manifest: Path) -> Iterator[tuple[Path, float]]:
    with manifest.open(newline="", encoding="utf-8") as source:
        rows = csv.DictReader(source, strict=True)
        if not {"frame", "timestamp_seconds"}.issubset(rows.fieldnames or ()):
            raise ValueError(f"{manifest} must contain frame and timestamp_seconds columns.")

        for row in rows:
            name = (row["frame"] or "").strip()
            frame_path = Path(name)
            if frame_path.name != name or frame_path.suffix.lower() != ".png":
                raise ValueError(f"Expected a PNG filename at {manifest}:{rows.line_num}.")
            try:
                timestamp = float(row["timestamp_seconds"] or "")
            except ValueError as error:
                raise ValueError(f"Invalid timestamp at {manifest}:{rows.line_num}.") from error
            yield manifest.parent / frame_path, timestamp


def analyze_frames(
    manifest: Path,
    read_frame: Callable[[Path], Frame | None],
    classify_frame: Callable[[Frame], SlingshotState],
) -> list[float]:
    def observations() -> Iterator[tuple[float, SlingshotState]]:
        for frame_path, timestamp in read_manifest(manifest):
            frame = read_frame(frame_path)
            if frame is None:
                raise ValueError(f"Could not read PNG frame: {frame_path}")
            yield timestamp, classify_frame(frame)

    return detect_launches(observations())


def read_image(path: Path) -> "NDArray[np.uint8] | None":
    import cv2

    if not path.is_file():
        return None
    return cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)


def read_template(path: Path) -> "NDArray[np.uint8]":
    template = read_image(path)
    if template is None:
        raise ValueError(f"Could not read template image: {path}")
    return template


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="Path to frames.csv next to the sampled PNG frames")
    parser.add_argument("--fork-template", type=Path, required=True, help="Grayscale reference for the fork")
    parser.add_argument(
        "--bird-template", action="append", required=True, metavar="KIND=PATH",
        help="Reference image for a bird kind. Repeat for each kind.",
    )
    args = parser.parse_args(argv)

    try:
        bird_paths: dict[str, Path] = {}
        for entry in args.bird_template:
            kind, _, path = entry.partition("=")
            if not kind.strip() or not path.strip():
                raise ValueError("Provide each --bird-template as KIND=PATH.")
            if kind in bird_paths:
                raise ValueError(f"Duplicate bird template kind: {kind}")
            bird_paths[kind] = Path(path)

        fork_template = read_template(args.fork_template)
        bird_templates = {kind: read_template(path) for kind, path in bird_paths.items()}
        classify = SlingshotClassifier(OpenCVBirdLocator(fork_template, bird_templates))
        launch_times = analyze_frames(args.manifest, read_image, classify.observe)
    except (csv.Error, ImportError, OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")

    print(json.dumps({"launch_times_seconds": launch_times}))


if __name__ == "__main__":
    main()
