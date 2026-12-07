"""Score calculations from readings at shot boundaries."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from itertools import pairwise
import math


@dataclass(frozen=True)
class ShotScore:
    shot_number: int
    launch_time_seconds: float
    score_before: int
    score_after: int
    points_added: int


def points_added(before: int, after: int) -> int:
    if before < 0 or after < 0:
        raise ValueError("Scores must be non-negative.")
    if after < before:
        raise ValueError("The score decreased between samples. Check for a restart or an OCR error.")
    return after - before


def measure_shot(
    before_seconds: float, after_seconds: float, read_score: Callable[[float], int]
) -> dict[str, int]:
    if not (math.isfinite(after_seconds) and 0 <= before_seconds < after_seconds):
        raise ValueError("Sample times must be finite and satisfy 0 <= before < after.")

    before = read_score(before_seconds)
    after = read_score(after_seconds)
    return {"score_before": before, "score_after": after, "points_added": points_added(before, after)}


def measure_shots(
    launch_times: Iterable[float], end_seconds: float, read_score_before: Callable[[float], int]
) -> list[ShotScore]:
    """Measure each shot from readings just before consecutive boundaries.

    The caller supplies the final boundary and a reader that can resolve a score
    strictly before a given boundary. The final boundary is typically the start
    of the end-of-level bonus.
    """
    boundaries = [*launch_times, end_seconds]
    if any(not math.isfinite(seconds) or seconds < 0 for seconds in boundaries) or any(
        start >= end for start, end in pairwise(boundaries)
    ):
        raise ValueError("Shot boundaries must be finite, non-negative, and strictly increasing.")
    if len(boundaries) == 1:
        return []

    shots = []
    before = read_score_before(boundaries[0])
    for number, (launch, end) in enumerate(pairwise(boundaries), start=1):
        after = read_score_before(end)
        try:
            gain = points_added(before, after)
        except ValueError as error:
            raise ValueError(f"Shot {number} ({before} -> {after}): {error}") from error
        shots.append(ShotScore(number, launch, before, after, gain))
        before = after
    return shots
