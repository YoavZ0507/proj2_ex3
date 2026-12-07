"""Read an on-screen score from a single frame of a video."""

from collections.abc import Iterable
import math
from pathlib import Path
import re
import subprocess

from scoring import ShotScore, measure_verified_shots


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


def prepare_score_image(frame_bytes: bytes, crop: list[float]) -> bytes:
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
    scale = 4 if light_digits else 3
    enlarged = cv2.resize(digits, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    if light_digits:
        _, binary = cv2.threshold(enlarged, 220, 255, cv2.THRESH_BINARY_INV)
        x, y, width, height = cv2.boundingRect(cv2.bitwise_not(binary))
        if width and height:
            binary = binary[y:y + height, x:x + width]
    else:
        _, binary = cv2.threshold(enlarged, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        if np.median(binary) == 0:
            binary = cv2.bitwise_not(binary)
    padded = cv2.copyMakeBorder(binary, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=255)
    encoded, image = cv2.imencode(".png", padded)
    if not encoded:
        raise ValueError("Could not encode the score crop as a PNG.")
    return image.tobytes()


def recognize_score(image: bytes, seconds: float) -> int:
    output = subprocess.run(
        [
            "tesseract", "stdin", "stdout", "-l", "eng", "--psm", "8", "-c",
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
    left, top, right, bottom = crop
    if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
        raise ValueError("Crop edges must be between 0 and 1 and form a non-empty box.")

    def read_frame_score(path: Path, seconds: float) -> int | None:
        try:
            return recognize_score(prepare_score_image(path.read_bytes(), crop), seconds)
        except (FileNotFoundError, ValueError):
            return None

    return measure_verified_shots(
        launch_times, frames, read_frame_score, bonus_start_seconds=bonus_start_seconds
    )
