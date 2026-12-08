"""Classify the slingshot using bird positions relative to the fork."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import math
from typing import TYPE_CHECKING

from launch_detection import PullPixels, SlingshotState

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray


@dataclass(frozen=True)
class BirdPosition:
    """Bird center relative to the fork, measured in fork widths."""

    kind: str
    x: float
    y: float
    pixels: PullPixels | None = None


@dataclass(frozen=True)
class BirdMatch:
    position: BirdPosition
    state: SlingshotState
    confidence: float


@dataclass(frozen=True)
class SlingshotReading:
    state: SlingshotState
    bird_offset: tuple[float, float] | None = None
    pixels: PullPixels | None = None


class SlingshotClassifier:
    def __init__(
        self,
        locate_bird: Callable[["NDArray[np.uint8]"], BirdPosition | list[BirdMatch] | None],
        max_gap_frames: int = 1,
    ):
        if max_gap_frames < 1:
            raise ValueError("The maximum gap must be at least one frame.")
        self._locate_bird = locate_bird
        self._max_gap_frames = max_gap_frames
        self._held_bird: BirdPosition | None = None
        self._frames_since_held = 0

    def observe(self, frame: "NDArray[np.uint8]") -> SlingshotState:
        return self.observe_pull(frame).state

    def observe_pull(self, frame: "NDArray[np.uint8]") -> SlingshotReading:
        """Classify one frame and include the offset of the selected stretched bird."""
        self._frames_since_held += 1
        if self._frames_since_held > self._max_gap_frames:
            self._held_bird = None
        matches = self._locate_bird(frame)
        if isinstance(matches, BirdPosition):
            matches = self._position_matches(matches)
        matches = matches or []

        held = self._held_bird
        if held is not None and any(
            match.state is SlingshotState.RELEASED
            and match.position.kind == held.kind
            and match.position.x - held.x >= 0.75
            for match in matches
        ):
            self._held_bird = None
            return SlingshotReading(SlingshotState.RELEASED)

        ready = max((match for match in matches if match.state is SlingshotState.READY),
                    key=lambda match: match.confidence, default=None)
        stretched = max((match for match in matches if match.state is SlingshotState.STRETCHED
                         and (held is None or match.position.kind == held.kind)),
                        key=lambda match: match.confidence, default=None)
        if ready is not None and (stretched is None or held is None or ready.confidence > stretched.confidence):
            self._held_bird = ready.position
            self._frames_since_held = 0
            return SlingshotReading(SlingshotState.READY)
        if stretched is not None:
            if held is not None:
                self._held_bird = stretched.position
                self._frames_since_held = 0
            position = stretched.position
            return SlingshotReading(SlingshotState.STRETCHED, (position.x, position.y), position.pixels)
        return SlingshotReading(SlingshotState.UNKNOWN)

    @staticmethod
    def _position_matches(bird: BirdPosition) -> list[BirdMatch]:
        if bird.x >= 1.0:
            return [BirdMatch(bird, SlingshotState.RELEASED, 1.0)]
        if bird.x < -0.55:
            return [BirdMatch(bird, SlingshotState.STRETCHED, 1.0)]
        if abs(bird.x) <= 0.55 and abs(bird.y) <= 0.75:
            return [BirdMatch(bird, SlingshotState.READY, 1.0)]
        return []


class OpenCVBirdLocator:
    """Find a fork and one nearby bird using grayscale image templates."""

    def __init__(
        self,
        fork_template: "NDArray[np.uint8]",
        bird_templates: Mapping[str, "NDArray[np.uint8]"],
    ):
        if not bird_templates:
            raise ValueError("At least one bird template is required.")
        self._fork = fork_template
        self._birds = dict(bird_templates)

    def __call__(self, frame: "NDArray[np.uint8]") -> BirdPosition | None:
        import cv2

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        fork_match = self._match(gray, self._fork)
        if fork_match is None:
            return None

        _, fork_x, fork_y = fork_match
        fork_height, fork_width = self._fork.shape[:2]
        center_x = fork_x + fork_width / 2
        center_y = fork_y + fork_height / 2
        height, width = gray.shape[:2]
        left = max(0, math.floor(center_x - 2.5 * fork_width))
        right = min(width, math.ceil(center_x + 4.5 * fork_width))
        top = max(0, math.floor(center_y - 2.5 * fork_width))
        bottom = min(height, math.ceil(center_y + 1.5 * fork_width))
        search_area = gray[top:bottom, left:right]

        best_score = 0.0
        bird = None
        for kind, template in self._birds.items():
            match = self._match(search_area, template)
            if match is not None and match[0] > best_score:
                best_score, x, y = match
                template_height, template_width = template.shape[:2]
                bird_x = left + x + template_width / 2
                bird_y = top + y + template_height / 2
                bird = BirdPosition(
                    kind,
                    (bird_x - center_x) / fork_width,
                    (bird_y - center_y) / fork_width,
                    PullPixels((center_x, center_y), (bird_x, bird_y)),
                )
        return bird

    @staticmethod
    def _match(image: "NDArray[np.uint8]", template: "NDArray[np.uint8]") -> tuple[float, int, int] | None:
        import cv2

        height, width = template.shape[:2]
        if not (0 < height <= image.shape[0] and 0 < width <= image.shape[1]):
            return None
        scores = cv2.matchTemplate(image, template, cv2.TM_CCOEFF_NORMED)
        _, confidence, _, (x, y) = cv2.minMaxLoc(scores)
        return (confidence, x, y) if confidence >= 0.75 else None
