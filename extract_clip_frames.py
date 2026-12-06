"""Extract a short video segment as numbered PNG files with sample times."""

import argparse
import csv
from decimal import Decimal
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def extract_clip_frames(
    video: Path, output: Path, *, start: float, duration: float, fps: int
) -> Path:
    if not math.isfinite(start) or start < 0:
        raise ValueError("Start time must be finite and non-negative.")
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Duration must be finite and positive.")
    if fps <= 0:
        raise ValueError("Frames per second must be positive.")
    if not video.is_file():
        raise ValueError(f"Video file does not exist: {video}")
    if output.exists():
        raise FileExistsError(f"Output directory already exists: {output}")

    count = math.ceil(Decimal(str(duration)) * fps)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".frame-extraction-", dir=output.parent) as work_dir:
        staged = Path(work_dir) / "frames"
        staged.mkdir()
        subprocess.run(
            [
                "ffmpeg", "-nostdin", "-v", "error", "-ss", str(start), "-i", str(video),
                "-map", "0:v:0", "-vf", f"fps={fps}:start_time=0", "-frames:v", str(count),
                "-start_number", "0", str(staged / "frame_%03d.png"),
            ],
            capture_output=True,
            check=True,
        )
        names = [f"frame_{index:03d}.png" for index in range(count)]
        expected = set(names)
        written = {frame.name for frame in staged.glob("frame_*.png") if frame.stat().st_size > 0}
        if written != expected:
            raise ValueError(
                f"Expected {count} numbered frames: {len(expected - written)} missing or empty, "
                f"{len(written - expected)} unexpected."
            )

        with (staged / "frames.csv").open("w", newline="", encoding="utf-8") as manifest:
            writer = csv.writer(manifest)
            writer.writerow(("frame", "timestamp_seconds"))
            writer.writerows((name, f"{start + index / fps:.6f}") for index, name in enumerate(names))
        staged.rename(output)
    return output / "frames.csv"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("output", type=Path, help="New directory for PNG files and frames.csv")
    parser.add_argument("--start", type=float, required=True, help="Start time in video seconds")
    parser.add_argument("--duration", type=float, required=True, help="Segment length in seconds")
    parser.add_argument("--fps", type=int, default=15, help="Sampling rate in frames per second")
    args = parser.parse_args(argv)

    try:
        manifest = extract_clip_frames(
            args.video, args.output, start=args.start, duration=args.duration, fps=args.fps
        )
    except subprocess.CalledProcessError as error:
        detail = error.stderr.decode("utf-8", errors="replace").strip()
        parser.exit(1, f"FFmpeg failed: {detail or error.returncode}\n")
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(manifest)


if __name__ == "__main__":
    main()
