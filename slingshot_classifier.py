"""Classify the slingshot using bird positions relative to the fork."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import math
from typing import TYPE_CHECKING

from launch_detection import SlingshotState

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray


@dataclass(frozen=True)
class BirdPosition:
    """Bird center relative to the fork, measured in fork widths."""

    kind: str
    x: float
    y: float


class SlingshotClassifier:
    def __init__(self, locate_bird: Callable[["NDArray[np.uint8]"], BirdPosition | None]):
        self._locate_bird = locate_bird
        self._previous_bird: BirdPosition | None = None
        self._previous_state = SlingshotState.UNKNOWN

    def observe(self, frame: "NDArray[np.uint8]") -> SlingshotState:
        bird = self._locate_bird(frame)
        state = SlingshotState.UNKNOWN

        if bird is not None:
            previous = self._previous_bird
            if (
                previous is not None
                and self._previous_state in (SlingshotState.READY, SlingshotState.STRETCHED)
                and bird.kind == previous.kind
                and bird.x >= 1.0
                and bird.x - previous.x >= 0.75
            ):
                state = SlingshotState.RELEASED
            elif bird.x < -0.55:
                state = SlingshotState.STRETCHED
            elif abs(bird.x) <= 0.55 and abs(bird.y) <= 0.75:
                state = SlingshotState.READY

        self._previous_bird = bird
        self._previous_state = state
        return state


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
                bird = BirdPosition(
                    kind,
                    (left + x + template_width / 2 - center_x) / fork_width,
                    (top + y + template_height / 2 - center_y) / fork_width,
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
