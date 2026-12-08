"""Render an HTML video report and a CSV from the same ranked shots."""

from collections.abc import Iterable, Mapping
import csv
from html import escape
from itertools import pairwise
import json
import math
import os
from pathlib import Path
from string import Template
from tempfile import TemporaryDirectory
from urllib.parse import quote

from launch_detection import PullPixels, PullSample
from ranking import RankedShot


CSV_COLUMNS = (
    "rank", "shot_number", "launch_time_seconds", "score_before", "score_after",
    "points_added", "share_percent", "issue",
)

REPORT_HTML = Template("""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Angry Birds shot report</title>
  <style>
    :root { color-scheme: light; font: 16px/1.5 system-ui, sans-serif; color: #222820; background: #f2f4ee; }
    * { box-sizing: border-box; }
    body { margin: 0; }
    main { max-width: 60rem; margin: auto; padding: clamp(1rem, 4vw, 2.5rem); }
    h1 { margin: 0 0 1rem; font-size: clamp(1.6rem, 4vw, 2.2rem); line-height: 1.2; }
    video { display: block; width: 100%; max-height: 60vh; margin-bottom: 1.25rem; background: #141713; border-radius: .5rem; }
    .table-wrap { overflow-x: auto; border: 1px solid #d6dcd0; border-radius: .5rem; background: #fff; }
    table { width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; }
    caption { text-align: left; padding: .75rem 1rem; }
    th, td { padding: .65rem .85rem; text-align: left; border-bottom: 1px solid #d6dcd0; }
    th { background: #e5e9df; white-space: nowrap; }
    tr:last-child td { border-bottom: 0; }
    .numeric { text-align: right; }
    .pull-preview { display: block; width: 9rem; height: auto; border-radius: .25rem; }
    .pull-note { display: block; color: #4b5447; font-size: .85rem; }
    .pull-metrics { margin: .4rem 0; font-size: .85rem; }
    .pull-metrics meter { display: block; width: 9rem; }
    button { font: inherit; color: #21491d; background: transparent; border: 0; padding: .15rem .2rem; text-decoration: underline; cursor: pointer; white-space: nowrap; }
    button:focus-visible, a:focus-visible { outline: 2px solid #21491d; outline-offset: 3px; }
    a { color: #21491d; }
  </style>
</head>
<body>
  <main>
    <h1>Angry Birds shot report</h1>
    <video id="recording" controls preload="metadata" src="$video_src">Your browser cannot play this video.</video>
    <div class="table-wrap">
      <table>
        <caption>Shot ranking</caption>
        <thead><tr>
          <th scope="col" class="numeric">Rank</th><th scope="col">Shot</th><th scope="col">Launch time</th>
          <th scope="col" class="numeric">Points added</th><th scope="col" class="numeric">Share</th>
          <th scope="col">Pull</th><th scope="col">Note</th>
        </tr></thead>
        <tbody>$shot_rows</tbody>
      </table>
    </div>
    $pull_scale_note
    <p><a href="shots.csv" download>Download CSV</a></p>
  </main>
  <script>
    const recording = document.querySelector('#recording');
    for (const button of document.querySelectorAll('button[data-time]')) {
      button.addEventListener('click', () => {
        recording.currentTime = Number(button.dataset.time);
        recording.scrollIntoView({block: 'nearest'});
        recording.play().catch(() => {});
      });
    }
  </script>
</body>
</html>
""")


def _report_row(result: RankedShot) -> dict[str, int | str | None]:
    shot = result.shot
    return {
        "rank": result.rank,
        "shot_number": shot.shot_number,
        "launch_time_seconds": f"{shot.launch_time_seconds:.6f}",
        "score_before": shot.score_before,
        "score_after": shot.score_after,
        "points_added": shot.points_added,
        "share_percent": f"{result.share * 100:.1f}" if result.share is not None else None,
        "issue": shot.issue or ("Uncertain score" if shot.points_added is None else None),
    }


def _measure_pull(sample: PullSample, reference: float | None) -> tuple[int | None, float, int | None]:
    angle = sample.angle_from_left_degrees
    degrees = round(angle) if angle is not None else None
    distance = sample.distance_fork_widths
    power = round(100 * min(distance / reference, 1)) if reference is not None else None
    return degrees, distance, power


def _pull_metrics(measurement: tuple[int | None, float, int | None] | None) -> str:
    if measurement is None:
        return '<span class="pull-note">Pull measurements unavailable</span>'

    degrees, distance, percent = measurement
    if degrees is None:
        angle_label = "Unavailable"
    elif degrees == 0:
        angle_label = "0° (straight left)"
    else:
        direction = "below" if degrees > 0 else "above"
        angle_label = f"{abs(degrees)}° {direction} horizontal"

    if percent is None:
        power = '<span class="pull-note">Power reference unavailable</span>'
    else:
        power = (f'<span>Pull power {percent}%</span>'
                 f'<meter min="0" max="100" value="{percent}" aria-label="Relative pull power">{percent}%</meter>')
    return (f'<div class="pull-metrics"><div>Pull angle {angle_label}</div>{power}'
            f'<span class="pull-note">Stretch {distance:.2f} fork widths</span></div>')


def _html_row(
    row: dict[str, int | str | None], pull_start: float | None, preview: str | None, metrics: str,
) -> str:
    timestamp = str(row["launch_time_seconds"])
    minutes, remainder = divmod(round(float(timestamp) * 100), 6000)
    seconds, centiseconds = divmod(remainder, 100)
    clock = f"{minutes:02d}:{seconds:02d}.{centiseconds:02d}"
    rank = row["rank"] if row["rank"] is not None else "—"
    points = f"{row['points_added']:,}" if row["points_added"] is not None else "—"
    share = f"{row['share_percent']}%" if row["share_percent"] is not None else "—"
    issue = escape(str(row["issue"] or ""))
    shot_number = row["shot_number"]
    pull_time = f"{pull_start:.6f}" if pull_start is not None else timestamp
    action = "Watch the pull" if pull_start is not None else "Watch launch"
    if preview is None:
        pull_image = '<span class="pull-note">Pull preview unavailable</span>'
    else:
        pull_image = (f'<img class="pull-preview" src="{preview}" loading="lazy" '
                      f'alt="Shot {shot_number} before release, with an arrow from the fork to the bird">')
    return (
        f'<tr><td class="numeric">{rank}</td><td>{shot_number}</td>'
        f'<td>{clock}</td>'
        f'<td class="numeric">{points}</td><td class="numeric">{share}</td>'
        f'<td>{pull_image}{metrics}<button type="button" data-time="{pull_time}" '
        f'aria-label="{action} for shot {shot_number}">{action}</button></td><td>{issue}</td></tr>\n'
    )


def render_pull_preview(frame_path: Path, pixels: PullPixels) -> bytes | None:
    """Crop the original frame around the pull and mark the direction of the drag."""
    import cv2

    frame = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
    if frame is None:
        return None

    height, width = frame.shape[:2]
    points = (pixels.fork, pixels.bird)
    if not all(0 <= x < width and 0 <= y < height for x, y in points):
        return None
    fork, bird = [(min(round(x), width - 1), min(round(y), height - 1)) for x, y in points]
    padding = max(16, round(math.dist(fork, bird) / 2))
    left = max(0, min(fork[0], bird[0]) - padding)
    top = max(0, min(fork[1], bird[1]) - padding)
    right = min(width, max(fork[0], bird[0]) + padding + 1)
    bottom = min(height, max(fork[1], bird[1]) + padding + 1)

    crop = frame[top:bottom, left:right].copy()
    start, end = [(x - left, y - top) for x, y in (fork, bird)]
    cv2.arrowedLine(crop, start, end, (18, 18, 18), 5, cv2.LINE_AA, tipLength=0.25)
    cv2.arrowedLine(crop, start, end, (0, 233, 255), 2, cv2.LINE_AA, tipLength=0.25)
    encoded, png = cv2.imencode(".png", crop)
    return png.tobytes() if encoded else None


def _write_pull_preview(result: RankedShot, frames: Mapping[float, Path], staged: Path) -> str | None:
    sample = result.launch.last_stretched_sample if result.launch is not None else None
    if sample is None or sample.pixels is None:
        return None
    frame = frames.get(sample.seconds)
    if frame is None:
        return None
    png = render_pull_preview(frame, sample.pixels)
    if png is None:
        return None
    name = f"pull-{result.shot.shot_number}.png"
    (staged / name).write_bytes(png)
    return name


def _playback_end(result: RankedShot, next_shot: RankedShot | None) -> float | None:
    shot = result.shot
    next_start = None
    if next_shot is not None:
        if next_shot.launch is not None:
            next_start = next_shot.launch.pull_start_seconds
        if next_start is None or next_start <= shot.launch_time_seconds:
            next_start = next_shot.shot.launch_time_seconds
    candidates = [time for time in (shot.score_after_seconds, next_start)
                  if time is not None and time > shot.launch_time_seconds]
    return min(candidates) if candidates else None


def write_report(
    ranked_shots: Iterable[RankedShot], video_path: Path, output_dir: Path, *,
    pull_frames: Mapping[float, Path] | None = None,
    pull_reference_fork_widths: float | None = None,
) -> tuple[Path, Path]:
    """Write the HTML, CSV, structured results, and available pull previews together."""
    if not video_path.is_file():
        raise FileNotFoundError(f"Video file does not exist: {video_path}")
    if output_dir.exists():
        raise FileExistsError(f"Report directory already exists: {output_dir}")

    frames = pull_frames if pull_frames is not None else {}
    ranked_shots = list(ranked_shots)
    chronological = sorted(ranked_shots, key=lambda result: result.shot.launch_time_seconds)
    next_shots = {result.shot.shot_number: following for result, following in pairwise(chronological)}
    video_src = quote(Path(os.path.relpath(video_path, output_dir)).as_posix(), safe="/")
    scale_note = ""
    if pull_reference_fork_widths is not None:
        scale_note = ('<p class="pull-note">Pull power is relative to the profile’s '
                      f'{pull_reference_fork_widths:g}-fork-width reference.</p>')

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".shot-report-", dir=output_dir.parent) as work_dir:
        staged = Path(work_dir) / "report"
        staged.mkdir()
        html_rows = []
        results = []
        with (staged / "shots.csv").open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=CSV_COLUMNS)
            writer.writeheader()
            for result in ranked_shots:
                row = _report_row(result)
                writer.writerow(row)
                pull_start = result.launch.pull_start_seconds if result.launch is not None else None
                sample = result.launch.last_stretched_sample if result.launch is not None else None
                measurement = _measure_pull(sample, pull_reference_fork_widths) if sample is not None else None
                preview = _write_pull_preview(result, frames, staged)
                html_rows.append(_html_row(row, pull_start, preview, _pull_metrics(measurement)))
                angle, distance, power = measurement or (None, None, None)
                results.append({
                    **row,
                    "launch_time_seconds": result.shot.launch_time_seconds,
                    "pull_start_seconds": pull_start,
                    "playback_end_seconds": _playback_end(result, next_shots.get(result.shot.shot_number)),
                    "angle_degrees": angle,
                    "distance_fork_widths": distance,
                    "power_percent": power,
                    "preview": preview,
                })
        shot_rows = "".join(html_rows) or '<tr><td colspan="7">No launches detected.</td></tr>'
        html = REPORT_HTML.substitute(video_src=escape(video_src, quote=True), shot_rows=shot_rows, pull_scale_note=scale_note)
        (staged / "report.html").write_text(html, encoding="utf-8")
        (staged / "results.json").write_text(json.dumps({"video": video_src, "shots": results}), encoding="utf-8")
        staged.rename(output_dir)
    return output_dir / "report.html", output_dir / "shots.csv"
