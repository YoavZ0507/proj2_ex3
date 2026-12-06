"""Score calculations for one shot."""

from collections.abc import Callable
import math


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
