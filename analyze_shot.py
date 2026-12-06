"""Measure the score gained between two manually selected video frames."""

import argparse
import json
from pathlib import Path
import subprocess

from scoring import measure_shot
from video_input import local_video
from video_score import read_score


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", help="Local video file or direct HTTP(S) link to a video file")
    parser.add_argument("--before", type=float, required=True, help="Seconds before the shot")
    parser.add_argument("--after", type=float, required=True, help="Seconds after the score settles")
    parser.add_argument(
        "--crop", type=float, nargs=4, required=True,
        metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"),
        help="Score box edges as fractions of frame width and height, measured from the top left",
    )
    parser.add_argument("--debug-dir", type=Path, help="Save the processed score images here")
    args = parser.parse_args(argv)

    left, top, right, bottom = args.crop
    if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
        parser.error("Crop edges must be between 0 and 1 and form a non-empty box.")

    try:
        with local_video(args.video) as video:
            result = measure_shot(
                args.before,
                args.after,
                lambda seconds: read_score(video, seconds, args.crop, args.debug_dir),
            )
    except subprocess.CalledProcessError as error:
        detail = error.stderr.decode("utf-8", errors="replace").strip()
        parser.exit(1, f"{error.cmd[0]} failed: {detail or error.returncode}\n")
    except (ImportError, OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")

    print(json.dumps(result))


if __name__ == "__main__":
    main()
