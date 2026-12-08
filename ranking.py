"""Rank shots by their verified contribution to the score."""

from collections.abc import Iterable
from dataclasses import dataclass

from launch_detection import LaunchEvent
from scoring import ShotScore


@dataclass(frozen=True)
class RankedShot:
    shot: ShotScore
    rank: int | None
    share: float | None
    launch: LaunchEvent | None = None


def rank_shots(shots: Iterable[ShotScore], *, launches: Iterable[LaunchEvent] = ()) -> list[RankedShot]:
    """Return scored shots first, with shares expressed as fractions of the scored total."""
    launches_by_time = {event.launch_seconds: event for event in launches}
    scored: list[tuple[int, ShotScore]] = []
    uncertain: list[ShotScore] = []
    for shot in shots:
        if shot.points_added is None:
            uncertain.append(shot)
        else:
            scored.append((shot.points_added, shot))

    total = sum(points for points, _ in scored)
    scored.sort(key=lambda entry: (-entry[0], entry[1].launch_time_seconds, entry[1].shot_number))
    uncertain.sort(key=lambda shot: (shot.launch_time_seconds, shot.shot_number))

    ranked = []
    rank = 0
    previous_points = None
    for position, (points, shot) in enumerate(scored, start=1):
        if points != previous_points:
            rank = position
        ranked.append(RankedShot(
            shot, rank, points / total if total else None, launches_by_time.get(shot.launch_time_seconds),
        ))
        previous_points = points

    ranked.extend(
        RankedShot(shot, None, None, launches_by_time.get(shot.launch_time_seconds)) for shot in uncertain
    )
    return ranked
