"""Identify launches from time-ordered observations of the slingshot."""

from collections.abc import Iterable
from enum import Enum, auto
import math


class SlingshotState(Enum):
    READY = auto()
    STRETCHED = auto()
    RELEASED = auto()
    UNKNOWN = auto()


def detect_launches(observations: Iterable[tuple[float, SlingshotState]]) -> list[float]:
    """Return release times after a ready observation, even if no stretch was seen.

    After a release or a loss of visibility, require a new ready observation.
    The timestamps are seconds from the start of the video.
    """
    launches: list[float] = []
    phase = SlingshotState.UNKNOWN
    previous_seconds = -1.0

    for seconds, state in observations:
        if not math.isfinite(seconds) or seconds < 0 or seconds <= previous_seconds:
            raise ValueError("Observation times must be finite, non-negative, and strictly increasing.")
        previous_seconds = seconds

        if state is SlingshotState.READY:
            phase = SlingshotState.READY
        elif state is SlingshotState.STRETCHED and phase in (SlingshotState.READY, SlingshotState.STRETCHED):
            phase = SlingshotState.STRETCHED
        else:
            if state is SlingshotState.RELEASED and phase in (SlingshotState.READY, SlingshotState.STRETCHED):
                launches.append(seconds)
            phase = SlingshotState.UNKNOWN

    return launches
