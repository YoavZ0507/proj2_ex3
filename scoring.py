"""Score calculations from readings at shot boundaries."""

from bisect import bisect_left
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from itertools import pairwise
import math
from pathlib import Path


@dataclass(frozen=True)
class ShotScore:
    shot_number: int
    launch_time_seconds: float
    score_before: int | None
    score_after: int | None
    points_added: int | None
    issue: str | None = None
    score_before_seconds: float | None = None
    score_after_seconds: float | None = None


@dataclass(frozen=True)
class _BoundaryScore:
    score: int | None = None
    seconds: float | None = None
    issue: str | None = None


def _validate_times(times: list[float], label: str) -> None:
    if any(not math.isfinite(seconds) or seconds < 0 for seconds in times) or any(
        start >= end for start, end in pairwise(times)
    ):
        raise ValueError(f"{label} must be finite, non-negative, and strictly increasing.")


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
    _validate_times(boundaries, "Shot boundaries")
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


def _confirm_score(
    samples: list[tuple[Path, float]], read_score: Callable[[Path, float], int | None]
) -> _BoundaryScore:
    latest = None
    for path, seconds in reversed(samples):
        score = read_score(path, seconds)
        if score is None or score < 0:
            continue
        if latest is None:
            latest = (score, seconds)
        elif score == latest[0]:
            return _BoundaryScore(score, latest[1])
        else:
            return _BoundaryScore(issue="The latest readable scores disagree")
    return _BoundaryScore(issue="Fewer than two readable scores")


def measure_verified_shots(
    launch_times: Iterable[float],
    frames: Iterable[tuple[Path, float]],
    read_score: Callable[[Path, float], int | None],
    *,
    bonus_start_seconds: float | None = None,
) -> list[ShotScore]:
    """Confirm each shared boundary from up to five recent frames strictly before it."""
    launches = list(launch_times)
    boundaries = launches if bonus_start_seconds is None else [*launches, bonus_start_seconds]
    _validate_times(boundaries, "Shot boundaries")
    if not launches:
        return []

    samples = list(frames)
    sample_times = [seconds for _, seconds in samples]
    _validate_times(sample_times, "Frame timestamps")

    confirmed = []
    first_sample = 0
    last_score = None
    for boundary in boundaries:
        end = bisect_left(sample_times, boundary, lo=first_sample)
        start = bisect_left(sample_times, boundary - 0.4, lo=max(first_sample, end - 5), hi=end)
        reading = _confirm_score(samples[start:end], read_score)
        if reading.score is not None:
            if last_score is not None and reading.score < last_score:
                reading = _BoundaryScore(issue=f"The score decreased from {last_score} to {reading.score}")
            else:
                last_score = reading.score
        confirmed.append(reading)
        first_sample = end

    if bonus_start_seconds is None:
        confirmed.append(_BoundaryScore(issue="The start of the end-of-level bonus is unknown"))

    shots = []
    for number, (launch, (before, after)) in enumerate(zip(launches, pairwise(confirmed), strict=True), start=1):
        issues = [f"{label}: {reading.issue}" for label, reading in [("Before", before), ("After", after)] if reading.issue]
        gain = points_added(before.score, after.score) if before.score is not None and after.score is not None else None
        shots.append(ShotScore(
            number, launch, before.score, after.score, gain, "; ".join(issues) or None, before.seconds, after.seconds
        ))
    return shots
