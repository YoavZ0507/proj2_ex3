"""Read extracted frames and report launch times in the original video."""

import argparse
from collections.abc import Callable, Iterator
import csv
import json
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar

from launch_calibration import read_calibration
from launch_detection import LaunchEvent, LaunchObservation, SlingshotState, detect_launch_events
from slingshot_classifier import OpenCVBirdLocator, SlingshotClassifier, SlingshotReading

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
    *,
    unknown_grace_seconds: float = 0,
) -> list[float]:
    events = analyze_launch_events(
        manifest, read_frame, lambda frame: SlingshotReading(classify_frame(frame)),
        unknown_grace_seconds=unknown_grace_seconds,
    )
    return [event.launch_seconds for event in events]


def analyze_launch_events(
    manifest: Path,
    read_frame: Callable[[Path], Frame | None],
    classify_frame: Callable[[Frame], SlingshotReading],
    *,
    unknown_grace_seconds: float = 0,
) -> list[LaunchEvent]:
    """Combine each manifest timestamp with the slingshot reading from that frame."""
    def observations() -> Iterator[LaunchObservation]:
        for frame_path, timestamp in read_manifest(manifest):
            frame = read_frame(frame_path)
            if frame is None:
                raise ValueError(f"Could not read PNG frame: {frame_path}")
            reading = classify_frame(frame)
            yield LaunchObservation(timestamp, reading.state, reading.bird_offset, reading.pixels)

    return detect_launch_events(observations(), unknown_grace_seconds=unknown_grace_seconds)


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
    templates = parser.add_mutually_exclusive_group(required=True)
    templates.add_argument("--fork-template", type=Path, help="Grayscale reference for the fork")
    templates.add_argument("--profile", type=Path, help="Calibrated launch reference boxes and sampling rate")
    parser.add_argument("--reference-frames", type=Path, help="Directory containing the profile's reference PNGs")
    parser.add_argument(
        "--bird-template", action="append", default=[], metavar="KIND=PATH",
        help="Reference image for a bird kind. Repeat for each kind.",
    )
    args = parser.parse_args(argv)

    try:
        if args.profile:
            if not args.reference_frames or args.bird_template:
                raise ValueError("Use --reference-frames with --profile to locate the calibrated PNGs.")
            calibration = read_calibration(args.profile, args.reference_frames, read_image)
            classifier = SlingshotClassifier(calibration.locate_bird, calibration.max_gap_frames)
            # A half-sample margin allows for the CSV's rounded timestamps.
            grace = (calibration.max_gap_frames + 0.5) / calibration.fps
        else:
            if not args.bird_template or args.reference_frames:
                raise ValueError("Provide --bird-template KIND=PATH with --fork-template.")
            fork_template = read_template(args.fork_template)
            bird_templates = {}
            for entry in args.bird_template:
                kind, _, path = entry.partition("=")
                if not kind.strip() or not path.strip():
                    raise ValueError("Provide each --bird-template as KIND=PATH.")
                if kind in bird_templates:
                    raise ValueError(f"Duplicate bird template kind: {kind}")
                bird_templates[kind] = read_template(Path(path))
            classifier = SlingshotClassifier(OpenCVBirdLocator(fork_template, bird_templates))
            grace = 0
        launch_times = analyze_frames(args.manifest, read_image, classifier.observe, unknown_grace_seconds=grace)
    except (csv.Error, ImportError, OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")

    print(json.dumps({"launch_times_seconds": launch_times}))


if __name__ == "__main__":
    main()
