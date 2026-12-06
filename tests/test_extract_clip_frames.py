import csv
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from extract_clip_frames import extract_clip_frames


class ClipFrameExtractionTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.video = self.directory / "recording.mp4"
        self.video.touch()
        self.output = self.directory / "calibration"

    @patch("extract_clip_frames.subprocess.run")
    def test_requests_the_right_clip_and_writes_its_timeline(self, run):
        def write_frames(command, **kwargs):
            pattern = command[-1]
            for index in range(30):
                Path(pattern % index).write_bytes(b"mock frame")

        run.side_effect = write_frames
        manifest = extract_clip_frames(self.video, self.output, start=40, duration=2, fps=15)

        run.assert_called_once()
        options = run.call_args.args[0]
        self.assertEqual(options[0], "ffmpeg")
        self.assertEqual(options[options.index("-ss") + 1], "40")
        self.assertEqual(options[options.index("-i") + 1], str(self.video))
        self.assertEqual(options[options.index("-vf") + 1], "fps=15:start_time=0")
        self.assertEqual(options[options.index("-frames:v") + 1], "30")
        self.assertEqual(options[options.index("-start_number") + 1], "0")
        self.assertTrue(run.call_args.kwargs["check"])

        self.assertEqual(manifest, self.output / "frames.csv")
        with manifest.open(newline="", encoding="utf-8") as timeline:
            samples = list(csv.DictReader(timeline))
        self.assertEqual(len(samples), 30)
        self.assertEqual(samples[0], {"frame": "frame_000.png", "timestamp_seconds": "40.000000"})
        self.assertEqual(samples[1], {"frame": "frame_001.png", "timestamp_seconds": "40.066667"})
        self.assertEqual(samples[-1], {"frame": "frame_029.png", "timestamp_seconds": "41.933333"})
        self.assertEqual(sorted(sample["frame"] for sample in samples), sorted(
            frame.name for frame in self.output.glob("*.png")
        ))

    @patch("extract_clip_frames.subprocess.run")
    def test_rejects_missing_numbered_frames_and_leaves_no_output(self, run):
        def write_incomplete_frames(command, **kwargs):
            pattern = command[-1]
            Path(pattern % 0).write_bytes(b"mock frame")
            Path(pattern % 2).write_bytes(b"unexpected frame")

        run.side_effect = write_incomplete_frames
        with self.assertRaisesRegex(ValueError, "Expected 2 numbered frames"):
            extract_clip_frames(self.video, self.output, start=40, duration=1, fps=2)
        self.assertFalse(self.output.exists())

    @patch("extract_clip_frames.subprocess.run")
    def test_rejects_invalid_requests_without_calling_ffmpeg(self, run):
        for start, duration, fps in [(-1, 2, 15), (40, 0, 15), (40, 2, 0), (float("nan"), 2, 15)]:
            with self.subTest(start=start, duration=duration, fps=fps):
                with self.assertRaises(ValueError):
                    extract_clip_frames(self.video, self.output, start=start, duration=duration, fps=fps)

        self.output.mkdir()
        with self.assertRaises(FileExistsError):
            extract_clip_frames(self.video, self.output, start=40, duration=2, fps=15)
        run.assert_not_called()

    @patch("extract_clip_frames.subprocess.run")
    def test_ffmpeg_failure_leaves_no_output(self, run):
        run.side_effect = subprocess.CalledProcessError(1, ["ffmpeg"], stderr=b"could not decode")
        with self.assertRaises(subprocess.CalledProcessError):
            extract_clip_frames(self.video, self.output, start=40, duration=2, fps=15)
        self.assertFalse(self.output.exists())
