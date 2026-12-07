"""Compare calibrated launch detection against manually annotated recordings."""

import json
import os
from pathlib import Path
import subprocess
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]


class LaunchRecordingTests(unittest.TestCase):
    def check_recording(self, role, manifest, reference_frames):
        result = subprocess.run(
            [
                sys.executable, "-B", str(ROOT / "analyze_launches.py"), str(manifest),
                "--profile", str(ROOT / "data" / "launch-calibration.json"),
                "--reference-frames", str(reference_frames),
            ],
            capture_output=True, text=True, timeout=120,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        timestamps = json.loads(result.stdout)["launch_times_seconds"]
        data = json.loads((ROOT / "data" / "recordings.json").read_text(encoding="utf-8"))
        recording = next(item for item in data["recordings"] if item["role"] == role)
        return timestamps, [shot["launch_window_seconds"] for shot in recording["shots"]]

    def test_development_calibration_clip_contains_one_launch(self):
        development = os.environ.get("ANGRY_BIRDS_LAUNCH_DEV_FRAMES")
        clip = os.environ.get("ANGRY_BIRDS_LAUNCH_CLIP_FRAMES")
        if not development or not clip:
            self.skipTest("Set the development and calibration frame directories.")
        timestamps, windows = self.check_recording("development", Path(clip) / "frames.csv", development)
        self.assertEqual(len(timestamps), 1, timestamps)
        self.assertGreaterEqual(timestamps[0], windows[-1][0])
        self.assertLess(timestamps[0], windows[-1][1])

    def assert_launch_windows(self, role, directory, development):
        timestamps, windows = self.check_recording(role, Path(directory) / "frames.csv", development)
        unmatched = timestamps.copy()
        missed = []
        for number, (start, end) in enumerate(windows, start=1):
            match = next((time for time in unmatched if start <= time < end), None)
            if match is None:
                missed.append(number)
            else:
                unmatched.remove(match)
        self.assertEqual((missed, unmatched), ([], []), f"Detected {timestamps}")

    def test_development_recording_matches_the_manual_launch_windows(self):
        development = os.environ.get("ANGRY_BIRDS_LAUNCH_DEV_FRAMES")
        if not development:
            self.skipTest("Set the development frame directory to load the calibrated templates.")
        self.assert_launch_windows("development", development, development)

    def test_validation_recording_matches_the_manual_launch_windows(self):
        development = os.environ.get("ANGRY_BIRDS_LAUNCH_DEV_FRAMES")
        validation = os.environ.get("ANGRY_BIRDS_LAUNCH_VALIDATION_FRAMES")
        if not development or not validation:
            self.skipTest("Set the development and validation frame directories.")
        self.assert_launch_windows("validation", validation, development)
