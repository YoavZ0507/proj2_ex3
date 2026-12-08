"""Identify launches from time-ordered observations of the slingshot."""

from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum, auto
import math


class SlingshotState(Enum):
    READY = auto()
    STRETCHED = auto()
    RELEASED = auto()
    UNKNOWN = auto()


@dataclass(frozen=True)
class PullPixels:
    """Fork anchor and bird center in pixels of the original sampled frame."""

    fork: tuple[float, float]
    bird: tuple[float, float]


@dataclass(frozen=True)
class LaunchObservation:
    """A timed slingshot state with an optional bird offset in fork widths."""

    seconds: float
    state: SlingshotState
    bird_offset: tuple[float, float] | None = None
    pixels: PullPixels | None = None


@dataclass(frozen=True)
class PullSample:
    seconds: float
    bird_offset: tuple[float, float]
    pixels: PullPixels | None = None

    @property
    def distance_fork_widths(self) -> float:
        return math.hypot(*self.bird_offset)

    @property
    def angle_degrees(self) -> float | None:
        """Direction from fork to bird, measured counterclockwise from screen right."""
        x, y = self.bird_offset
        if x == 0 and y == 0:
            return None
        return math.degrees(math.atan2(-y, x)) % 360

    @property
    def angle_from_left_degrees(self) -> float | None:
        """Measure from screen left, positive downward and negative upward."""
        angle = self.angle_degrees
        return angle - 180 if angle is not None else None


@dataclass(frozen=True)
class LaunchEvent:
    launch_seconds: float
    pull_start_seconds: float | None = None
    last_stretched_sample: PullSample | None = None


def detect_launches(
    observations: Iterable[tuple[float, SlingshotState]], *, unknown_grace_seconds: float = 0
) -> list[float]:
    """Return release times after a ready observation, even if no stretch was seen."""
    events = detect_launch_events(
        (LaunchObservation(seconds, state) for seconds, state in observations),
        unknown_grace_seconds=unknown_grace_seconds,
    )
    return [event.launch_seconds for event in events]


def detect_launch_events(
    observations: Iterable[LaunchObservation], *, unknown_grace_seconds: float = 0
) -> list[LaunchEvent]:
    """Record each release, the first observed stretch, and the last known held position.

    After a release or a loss of visibility beyond the grace period, require a new ready observation.
    The timestamps are seconds from the start of the video.
    """
    if not math.isfinite(unknown_grace_seconds) or unknown_grace_seconds < 0:
        raise ValueError("The visibility grace period must be finite and non-negative.")
    launches: list[LaunchEvent] = []
    phase = SlingshotState.UNKNOWN
    previous_seconds = -1.0
    last_held_seconds = -1.0
    lost_visibility = False
    pull_start_seconds: float | None = None
    last_stretched_sample: PullSample | None = None

    for observation in observations:
        seconds, state = observation.seconds, observation.state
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
            pull_start_seconds = None
            last_stretched_sample = None
        elif state is SlingshotState.STRETCHED and phase in (SlingshotState.READY, SlingshotState.STRETCHED):
            if phase is SlingshotState.READY:
                pull_start_seconds = seconds
            if observation.bird_offset is not None:
                last_stretched_sample = PullSample(seconds, observation.bird_offset, observation.pixels)
            phase = SlingshotState.STRETCHED
            last_held_seconds = seconds
            lost_visibility = False
        elif state is SlingshotState.UNKNOWN and unknown_grace_seconds > 0 and phase is not SlingshotState.UNKNOWN:
            lost_visibility = True
        else:
            if state is SlingshotState.RELEASED and phase in (SlingshotState.READY, SlingshotState.STRETCHED):
                launches.append(LaunchEvent(seconds, pull_start_seconds, last_stretched_sample))
            phase = SlingshotState.UNKNOWN
            lost_visibility = False

    return launches
