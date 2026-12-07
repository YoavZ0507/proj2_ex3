"""Identify launches from time-ordered observations of the slingshot."""

from collections.abc import Iterable
from enum import Enum, auto
import math


class SlingshotState(Enum):
    READY = auto()
    STRETCHED = auto()
    RELEASED = auto()
    UNKNOWN = auto()


def detect_launches(
    observations: Iterable[tuple[float, SlingshotState]], *, unknown_grace_seconds: float = 0
) -> list[float]:
    """Return release times after a ready observation, even if no stretch was seen.

    After a release or a loss of visibility beyond the grace period, require a new ready observation.
    The timestamps are seconds from the start of the video.
    """
    if not math.isfinite(unknown_grace_seconds) or unknown_grace_seconds < 0:
        raise ValueError("The visibility grace period must be finite and non-negative.")
    launches: list[float] = []
    phase = SlingshotState.UNKNOWN
    previous_seconds = -1.0
    last_held_seconds = -1.0
    lost_visibility = False

    for seconds, state in observations:
        if not math.isfinite(seconds) or seconds < 0 or seconds <= previous_seconds:
            raise ValueError("Observation times must be finite, non-negative, and strictly increasing.")
        previous_seconds = seconds

        if lost_visibility and seconds - last_held_seconds > unknown_grace_seconds:
            phase = SlingshotState.UNKNOWN
            lost_visibility = False
        if state is SlingshotState.READY:
            phase = SlingshotState.READY
            last_held_seconds = seconds
            lost_visibility = False
        elif state is SlingshotState.STRETCHED and phase in (SlingshotState.READY, SlingshotState.STRETCHED):
            phase = SlingshotState.STRETCHED
            last_held_seconds = seconds
            lost_visibility = False
        elif state is SlingshotState.UNKNOWN and unknown_grace_seconds > 0 and phase is not SlingshotState.UNKNOWN:
            lost_visibility = True
        else:
            if state is SlingshotState.RELEASED and phase in (SlingshotState.READY, SlingshotState.STRETCHED):
                launches.append(seconds)
            phase = SlingshotState.UNKNOWN
            lost_visibility = False

    return launches
