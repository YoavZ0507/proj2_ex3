from contextlib import redirect_stdout
import csv
from io import StringIO
import json
import math
from pathlib import Path
from subprocess import CompletedProcess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from analyze_video import DEFAULT_PROFILE, main, probe_video_duration
from launch_calibration import LaunchCalibration
from launch_detection import PullPixels
from slingshot_classifier import BirdPosition


class VideoAnalysisTests(unittest.TestCase):
    @patch("analyze_video.subprocess.run")
    def test_probe_uses_video_duration_and_can_fall_back_to_container_duration(self, run):
        video = Path("recording.mp4")
        cases = [
            ({"streams": [{"duration": "64.966667"}], "format": {"duration": "65.1"}}, 64.966667),
            ({"streams": [{}], "format": {"duration": "12.5"}}, 12.5),
            ({"streams": [{"duration": "N/A"}], "format": {"duration": "18"}}, 18.0),
        ]
        for metadata, expected in cases:
            with self.subTest(metadata=metadata):
                run.return_value = CompletedProcess([], 0, stdout=json.dumps(metadata).encode())
                self.assertEqual(probe_video_duration(video), expected)
        self.assertIn("ffprobe", run.call_args.args[0])
        self.assertEqual(run.call_args.args[0][-1], str(video))

        for metadata in [{"streams": []}, {"streams": [{}], "format": {"duration": "NaN"}}]:
            with self.subTest(metadata=metadata):
                run.return_value = CompletedProcess([], 0, stdout=json.dumps(metadata).encode())
                with self.assertRaises(ValueError):
                    probe_video_duration(video)

    @patch("reporting.render_pull_preview")
    @patch("video_score.recognize_score")
    @patch("video_score.prepare_score_image", return_value=b"score crop")
    @patch("analyze_video.read_image")
    @patch("analyze_video.extract_clip_frames")
    @patch("analyze_video.probe_video_duration", return_value=64.966667)
    @patch("analyze_video.read_calibration")
    def test_cli_connects_the_pipeline_and_produces_both_reports(
        self, calibrate, probe, extract, read_image, prepare_image, recognize, render_preview
    ):
        times = [3.7, 3.8, 3.9, 4.0, 11.8, 11.9, 12.0, 16.8, 16.9, 17.0]

        def fake_extract(video, output, **options):
            output.mkdir()
            manifest = output / "frames.csv"
            with manifest.open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow(("frame", "timestamp_seconds"))
                for index, time in enumerate(times):
                    name = f"frame_{index:03d}.png"
                    (output / name).write_bytes(b"fixture frame")
                    writer.writerow((name, time))
            return manifest

        ready = BirdPosition("red", 0, 0)
        flight = BirdPosition("red", 1.5, 0)
        last_pixels = PullPixels((40, 35), (20, 39))
        birds = {
            3.7: ready,
            3.8: BirdPosition("red", -2, 0.2, PullPixels((40, 35), (0, 39))),
            3.9: BirdPosition("red", -1, 0.2, last_pixels),
            4.0: flight, 11.9: ready, 12.0: flight,
        }
        calibrate.return_value = LaunchCalibration(birds.get, fps=15, max_gap_frames=5, pull_reference_fork_widths=2)
        extract.side_effect = fake_extract
        read_image.side_effect = lambda frame: times[int(frame.stem.rsplit("_", 1)[1])]
        render_preview.side_effect = lambda frame, pixels: b"arrow over " + frame.read_bytes()
        scores = {3.8: 0, 3.9: 0, 11.8: 13140, 11.9: 13140, 16.8: 15970, 16.9: 15970}
        recognize.side_effect = lambda image, seconds, *, psm: scores[seconds]
        stdout = StringIO()

        with TemporaryDirectory() as directory, redirect_stdout(stdout):
            root = Path(directory)
            video = root / "development.mp4"
            video.touch()
            output = root / "output"
            references = root / "references"
            main([
                str(video), str(output), "--reference-frames", str(references), "--score-crop",
                "0.8", "0.05", "0.9", "0.1", "--bonus-start", "17",
            ])

            paths = json.loads(stdout.getvalue())
            self.assertEqual(paths, {"html": str(output / "report.html"), "csv": str(output / "shots.csv")})
            with Path(paths["csv"]).open(newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(
                [(row["rank"], row["launch_time_seconds"], row["points_added"], row["share_percent"]) for row in rows],
                [("1", "4.000000", "13140", "82.3"), ("2", "12.000000", "2830", "17.7")],
            )
            html = Path(paths["html"]).read_text(encoding="utf-8")
            self.assertIn('src="../development.mp4"', html)
            self.assertIn('<td>00:04.00</td>', html)
            self.assertEqual(html.count('<button '), 2)
            self.assertNotIn('data-time="4.000000"', html)
            self.assertIn('data-time="3.800000" aria-label="Watch the pull for shot 1"', html)
            self.assertIn('data-time="12.000000" aria-label="Watch launch for shot 2"', html)
            self.assertIn('src="pull-1.png"', html)
            self.assertIn("Pull angle 11° below horizontal", html)
            self.assertIn('<meter min="0" max="100" value="51"', html)
            self.assertEqual((output / "pull-1.png").read_bytes(), b"arrow over fixture frame")
            self.assertFalse((output / "pull-2.png").exists())
            self.assertFalse(extract.call_args.args[1].parent.exists())

        calibrate.assert_called_once_with(DEFAULT_PROFILE, references, read_image)
        probe.assert_called_once_with(video)
        extract.assert_called_once()
        self.assertEqual(extract.call_args.kwargs["fps"], 15)
        self.assertEqual(math.ceil(extract.call_args.kwargs["duration"] * 15), 974)
        render_preview.assert_called_once_with(extract.call_args.args[1] / "frame_002.png", last_pixels)
        prepare_image.assert_called_with(b"fixture frame", [0.8, 0.05, 0.9, 0.1], grayscale=False)
        self.assertEqual([entry.args[1] for entry in recognize.call_args_list], [
            3.9, 3.8, 11.9, 11.8, 16.9, 16.8,
        ])
