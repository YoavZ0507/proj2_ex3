"""Read an on-screen score from a single frame of a video."""

from collections.abc import Iterable
from functools import partial
import math
from pathlib import Path
import re
from statistics import median_low
import subprocess
from typing import TYPE_CHECKING

from scoring import ShotScore, measure_verified_shots

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray


def _validate_crop(crop: list[float]) -> None:
    left, top, right, bottom = crop
    if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
        raise ValueError("Crop edges must be between 0 and 1 and form a non-empty box.")


def resolve_game_score_crop(frames: Iterable["NDArray[np.uint8]"], crop: list[float]) -> list[float]:
    """Map a crop inside the game picture back to fractions of the full frame."""
    import numpy as np

    _validate_crop(crop)
    bounds_by_size = {}
    for frame in frames:
        height, width = frame.shape
        bright = frame > 24
        if np.count_nonzero(bright) < 0.05 * height * width:
            continue  # Ignore blank frames and dark transitions.
        visible_columns = np.flatnonzero(bright.sum(axis=0) > 0.02 * height)
        visible_rows = np.flatnonzero(bright.sum(axis=1) > 0.02 * width)
        left, right = int(visible_columns[0]), int(visible_columns[-1]) + 1
        top, bottom = int(visible_rows[0]), int(visible_rows[-1]) + 1
        if 4 * (right - left) >= width and 4 * (bottom - top) >= height:
            bounds_by_size.setdefault((width, height), []).append((left, top, right, bottom))

    if not bounds_by_size:
        return crop
    width, height = max(bounds_by_size, key=lambda size: len(bounds_by_size[size]))
    left, top, right, bottom = map(median_low, zip(*bounds_by_size[width, height]))
    game_width, game_height = right - left, bottom - top
    x1, y1, x2, y2 = crop
    return [
        (left + x1 * game_width) / width,
        (top + y1 * game_height) / height,
        (left + x2 * game_width) / width,
        (top + y2 * game_height) / height,
    ]


def extract_frame(video: Path, seconds: float) -> bytes:
    frame = subprocess.run(
        [
            "ffmpeg", "-nostdin", "-v", "error", "-ss", str(seconds),
            "-i", str(video), "-map", "0:v:0", "-frames:v", "1",
            "-c:v", "png", "-f", "image2pipe", "pipe:1",
        ],
        capture_output=True,
        check=True,
    ).stdout
    if not frame:
        raise ValueError(f"No video frame at {seconds:g} seconds.")
    return frame


def prepare_score_image(frame_bytes: bytes, crop: list[float], *, grayscale: bool = False) -> bytes:
    import cv2
    import numpy as np

    frame = cv2.imdecode(np.frombuffer(frame_bytes, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if frame is None:
        raise ValueError("Could not decode the frame returned by FFmpeg.")

    height, width = frame.shape
    left, top, right, bottom = crop
    digits = frame[
        int(top * height):math.ceil(bottom * height),
        int(left * width):math.ceil(right * width),
    ]
    # Angry Birds draws white digits with dark outlines over the sky.
    light_digits = np.median(digits) < 210 and np.any(digits > 220)
    scale = 4 if grayscale or light_digits else 3
    enlarged = cv2.resize(digits, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    border = cv2.BORDER_CONSTANT
    if grayscale:
        processed = enlarged
        border = cv2.BORDER_REPLICATE
    elif light_digits:
        _, processed = cv2.threshold(enlarged, 220, 255, cv2.THRESH_BINARY_INV)
        x, y, width, height = cv2.boundingRect(cv2.bitwise_not(processed))
        if width and height:
            processed = processed[y:y + height, x:x + width]
    else:
        _, processed = cv2.threshold(enlarged, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        if np.median(processed) == 0:
            processed = cv2.bitwise_not(processed)
    padded = cv2.copyMakeBorder(processed, 12, 12, 12, 12, border, value=255)
    encoded, image = cv2.imencode(".png", padded)
    if not encoded:
        raise ValueError("Could not encode the score crop as a PNG.")
    return image.tobytes()


def recognize_score(image: bytes, seconds: float, *, psm: int = 8) -> int:
    output = subprocess.run(
        [
            "tesseract", "stdin", "stdout", "-l", "eng", "--psm", str(psm), "-c",
            "tessedit_char_whitelist=0123456789",
        ],
        input=image,
        capture_output=True,
        check=True,
    ).stdout.decode("ascii", errors="replace").strip()
    if not re.fullmatch(r"[0-9]+", output):
        raise ValueError(f"Could not read a score at {seconds:g} seconds. Check the score crop.")
    return int(output)


def read_score(
    video: Path, seconds: float, crop: list[float], debug_dir: Path | None = None
) -> int:
    frame = extract_frame(video, seconds)
    image = prepare_score_image(frame, crop)
    if debug_dir is not None:
        debug_dir.mkdir(parents=True, exist_ok=True)
        (debug_dir / f"score_{seconds}.png").write_bytes(image)
    return recognize_score(image, seconds)


def score_sampled_shots(
    launch_times: Iterable[float],
    frames: Iterable[tuple[Path, float]],
    crop: list[float],
    *,
    bonus_start_seconds: float | None = None,
) -> list[ShotScore]:
    """Run score verification on extracted PNGs and their video timestamps."""
    _validate_crop(crop)

    def read_frame_score(path: Path, seconds: float, *, grayscale: bool = False) -> int | None:
        try:
            image = prepare_score_image(path.read_bytes(), crop, grayscale=grayscale)
            return recognize_score(image, seconds, psm=7 if grayscale else 8)
        except (FileNotFoundError, ValueError):
            return None

    return measure_verified_shots(
        launch_times, frames, read_frame_score, bonus_start_seconds=bonus_start_seconds,
        alternate_read_score=partial(read_frame_score, grayscale=True),
    )
