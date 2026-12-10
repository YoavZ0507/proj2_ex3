"""Analyze an Angry Birds recording and write the HTML and CSV shot reports."""

import argparse
from collections.abc import Callable
import csv
import json
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from analyze_launches import analyze_launch_events, read_image, read_manifest
from extract_clip_frames import extract_clip_frames
from launch_calibration import read_calibration
from ranking import rank_shots
from reporting import write_report
from slingshot_classifier import SlingshotClassifier
from video_score import resolve_game_score_crop, score_sampled_shots


DEFAULT_PROFILE = Path(__file__).resolve().parent / "data" / "launch-calibration.json"


def probe_video_duration(video: Path) -> float:
    result = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
            "stream=duration:format=duration", "-of", "json", str(video),
        ],
        capture_output=True,
        check=True,
    )
    metadata = json.loads(result.stdout)
    streams = metadata.get("streams", [])
    if not streams:
        raise ValueError(f"No video stream found in {video}.")
    for source in (streams[0], metadata.get("format", {})):
        try:
            duration = float(source.get("duration", ""))
        except (TypeError, ValueError):
            continue
        if math.isfinite(duration) and duration > 0:
            return duration
    raise ValueError(f"Could not determine the video duration: {video}")


def analyze_video(
    video: Path,
    output_dir: Path,
    *,
    reference_frames: Path,
    score_crop: list[float],
    score_crop_in_game: bool = False,
    bonus_start_seconds: float | None = None,
    profile: Path = DEFAULT_PROFILE,
    on_stage: Callable[[int], None] | None = None,
) -> tuple[Path, Path]:
    """Run the calibrated analyzer from one local recording to both reports."""
    if not video.is_file():
        raise FileNotFoundError(f"Video file does not exist: {video}")
    if output_dir.exists():
        raise FileExistsError(f"Report directory already exists: {output_dir}")

    if on_stage is not None:
        on_stage(0)
    calibration = read_calibration(profile, reference_frames, read_image)
    duration = probe_video_duration(video)
    if bonus_start_seconds is not None and not 0 < bonus_start_seconds <= duration:
        raise ValueError("The bonus start time must fall within the video.")
    sample_count = max(1, math.floor(duration * calibration.fps))
    # Request only complete sample periods. The half-sample margin keeps the
    # extractor's ceiling from adding a frame because of float rounding.
    sample_duration = (sample_count - 0.5) / calibration.fps

    with TemporaryDirectory(prefix="angry-birds-analysis-") as directory:
        manifest = extract_clip_frames(
            video, Path(directory) / "frames", start=0, duration=sample_duration, fps=calibration.fps
        )
        if on_stage is not None:
            on_stage(1)
        classifier = SlingshotClassifier(calibration.locate_bird, calibration.max_gap_frames)
        grace = (calibration.max_gap_frames + 0.5) / calibration.fps
        launches = analyze_launch_events(manifest, read_image, classifier.observe_pull, unknown_grace_seconds=grace)
        if on_stage is not None:
            on_stage(2)
        frames = list(read_manifest(manifest))
        if score_crop_in_game and launches:
            sample_indices = sorted({len(frames) * n // 10 for n in range(1, 10)})
            samples = (read_image(frames[index][0]) for index in sample_indices)
            score_crop = resolve_game_score_crop((frame for frame in samples if frame is not None), score_crop)
        shots = score_sampled_shots(
            [event.launch_seconds for event in launches], frames, score_crop,
            bonus_start_seconds=bonus_start_seconds,
        )
        return write_report(
            rank_shots(shots, launches=launches), video, output_dir,
            pull_frames={seconds: path for path, seconds in frames},
            pull_reference_fork_widths=calibration.pull_reference_fork_widths,
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path, help="Path to a local video file")
    parser.add_argument("output", type=Path, help="New directory for report.html and shots.csv")
    parser.add_argument("--profile", type=Path, default=DEFAULT_PROFILE, help="Launch calibration JSON")
    parser.add_argument("--reference-frames", type=Path, required=True, help="Calibrated development PNGs")
    crops = parser.add_mutually_exclusive_group(required=True)
    crops.add_argument(
        "--score-crop", type=float, nargs=4, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"),
        help="Edges of the scoreboard crop as fractions of the video frame",
    )
    crops.add_argument(
        "--game-score-crop", type=float, nargs=4, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"),
        help="Edges of the scoreboard crop as fractions of the game picture, excluding black bars",
    )
    parser.add_argument("--bonus-start", type=float, help="Known start of the end-of-level bonus in seconds")
    args = parser.parse_args(argv)

    try:
        html, csv_report = analyze_video(
            args.video,
            args.output,
            reference_frames=args.reference_frames,
            score_crop=args.game_score_crop if args.game_score_crop is not None else args.score_crop,
            score_crop_in_game=args.game_score_crop is not None,
            bonus_start_seconds=args.bonus_start,
            profile=args.profile,
        )
    except subprocess.CalledProcessError as error:
        detail = error.stderr.decode("utf-8", errors="replace").strip()
        parser.exit(1, f"{error.cmd[0]} failed: {detail or error.returncode}\n")
    except (csv.Error, ImportError, OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")

    print(json.dumps({"html": str(html), "csv": str(csv_report)}))


if __name__ == "__main__":
    main()
