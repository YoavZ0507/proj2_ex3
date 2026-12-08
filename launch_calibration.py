"""Locate birds in the ready, stretched, and flight positions from reference frames."""

from collections.abc import Callable
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING

from launch_detection import PullPixels, SlingshotState
from slingshot_classifier import BirdMatch, BirdPosition, OpenCVBirdLocator

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray


SEARCH_BY_STATE = {
    SlingshotState.READY: (-0.48, 0.48, 0.65, 0.84),
    SlingshotState.STRETCHED: (-2.2, -0.6, 1.3, 0.83),
    SlingshotState.RELEASED: (0.8, 3.55, 1.5, 0.88),
}


@dataclass(frozen=True)
class BirdReference:
    kind: str
    state: SlingshotState
    image: "NDArray[np.uint8]"


class CalibratedBirdLocator:
    def __init__(self, fork, birds: list[BirdReference], anchor: tuple[float, float], frame_height: int):
        self._fork = fork
        self._birds = birds
        self._anchor = anchor
        self._frame_height = frame_height

    def __call__(self, frame: "NDArray[np.uint8]") -> list[BirdMatch]:
        import cv2
        import numpy as np

        original_height, original_width = frame.shape[:2]
        height, width = original_height, original_width
        if height != self._frame_height:
            frame = cv2.resize(frame, (round(width * self._frame_height / height), self._frame_height))
            height, width = frame.shape[:2]
        fork_match = OpenCVBirdLocator._match(frame, self._fork)
        if fork_match is None:
            return []

        _, fork_x, fork_y = fork_match
        fork_width = self._fork.shape[1]
        center_x = fork_x + self._anchor[0]
        center_y = fork_y + self._anchor[1]
        scale_x, scale_y = original_width / width, original_height / height
        original_fork = (center_x * scale_x, center_y * scale_y)
        left = max(0, round(center_x - 2.5 * fork_width))
        right = min(width, round(center_x + 4.5 * fork_width))
        top = max(0, round(center_y - 2.5 * fork_width))
        bottom = min(height, round(center_y + 1.75 * fork_width))
        area = frame[top:bottom, left:right]

        matches = []
        for bird in self._birds:
            bird_height, bird_width = bird.image.shape
            if bird_height > area.shape[0] or bird_width > area.shape[1]:
                continue
            scores = cv2.matchTemplate(area, bird.image, cv2.TM_CCOEFF_NORMED)
            xs = (np.arange(scores.shape[1]) + left + bird_width / 2 - center_x) / fork_width
            ys = (np.arange(scores.shape[0]) + top + bird_height / 2 - center_y) / fork_width
            min_x, max_x, max_y, threshold = SEARCH_BY_STATE[bird.state]
            possible = (np.abs(ys[:, None]) <= max_y) & (min_x <= xs[None, :]) & (xs[None, :] <= max_x)
            if not possible.any():
                continue
            _, confidence, _, (x, y) = cv2.minMaxLoc(scores, mask=possible.astype(np.uint8))
            if confidence >= threshold:
                bird_x = left + x + bird_width / 2
                bird_y = top + y + bird_height / 2
                pixels = PullPixels(original_fork, (bird_x * scale_x, bird_y * scale_y))
                position = BirdPosition(
                    bird.kind, (bird_x - center_x) / fork_width, (bird_y - center_y) / fork_width, pixels,
                )
                matches.append(BirdMatch(position, bird.state, confidence))
        return matches


@dataclass(frozen=True)
class LaunchCalibration:
    locate_bird: CalibratedBirdLocator
    fps: int
    max_gap_frames: int
    pull_reference_fork_widths: float | None = None


def read_calibration(
    path: Path, reference_frames: Path, read_image: Callable[[Path], "NDArray[np.uint8] | None"]
) -> LaunchCalibration:
    data = json.loads(path.read_text(encoding="utf-8"))

    def crop(reference):
        filename = reference["frame"]
        if Path(filename).name != filename or Path(filename).suffix.lower() != ".png":
            raise ValueError(f"Expected a PNG filename in calibration: {filename}")
        frame_path = reference_frames / filename
        frame = read_image(frame_path)
        if frame is None:
            raise ValueError(f"Could not read calibration frame: {frame_path}")
        left, top, right, bottom = reference["box"]
        height, width = frame.shape[:2]
        if not (0 <= left < right <= width and 0 <= top < bottom <= height):
            raise ValueError(f"Calibration box is outside the frame: {frame_path}")
        return frame[top:bottom, left:right], height

    try:
        fps = data["fps"]
        max_gap = data["max_gap_frames"]
        if type(fps) is not int or type(max_gap) is not int or min(fps, max_gap) < 1:
            raise ValueError("Calibration fps and max_gap_frames must be positive integers.")
        pull_reference = data.get("pull_reference_fork_widths")
        if pull_reference is not None and (
            type(pull_reference) not in (float, int) or not math.isfinite(pull_reference) or pull_reference <= 0
        ):
            raise ValueError("The pull reference must be finite and positive, in fork widths.")
        fork, reference_height = crop(data["fork"])
        anchor = tuple(data["fork"]["anchor"])
        if len(anchor) != 2 or not (0 <= anchor[0] < fork.shape[1] and 0 <= anchor[1] < fork.shape[0]):
            raise ValueError("The fork anchor must be inside the fork template.")

        birds = []
        for entry in data["birds"]:
            state = SlingshotState[entry["state"]]
            if state not in SEARCH_BY_STATE:
                raise ValueError(f"Unsupported calibration state: {state.name}")
            image, height = crop(entry)
            if height != reference_height:
                raise ValueError("Reference frames must use the same image height.")
            birds.append(BirdReference(entry["kind"], state, image))
        if not birds:
            raise ValueError("At least one calibrated bird reference is required.")
    except (KeyError, TypeError) as error:
        raise ValueError(f"Invalid launch calibration in {path}: {error}") from error
    return LaunchCalibration(CalibratedBirdLocator(fork, birds, anchor, reference_height), fps, max_gap, pull_reference)
