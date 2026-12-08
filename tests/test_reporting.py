import csv
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, Mock, call, patch, sentinel

from launch_detection import LaunchEvent, PullPixels, PullSample
from ranking import rank_shots
from reporting import render_pull_preview, write_report
from scoring import ShotScore


class PullPreviewTests(unittest.TestCase):
    def test_draws_the_arrow_between_the_points_after_cropping_the_original_frame(self):
        frame_path = Path("frame_002.png")
        frame = MagicMock(shape=(100, 120, 3))
        frame.__getitem__.return_value.copy.return_value = sentinel.crop
        cv2 = Mock()
        cv2.imread.return_value = frame
        cv2.imencode.return_value = (True, Mock(tobytes=Mock(return_value=b"preview")))
        pixels = PullPixels((65, 40), (41, 52))

        with patch.dict(sys.modules, {"cv2": cv2}):
            self.assertEqual(render_pull_preview(frame_path, pixels), b"preview")

        cv2.imread.assert_called_once_with(str(frame_path), cv2.IMREAD_COLOR)
        frame.__getitem__.assert_called_once_with((slice(24, 69), slice(25, 82)))
        self.assertEqual(cv2.arrowedLine.call_args_list, [
            call(sentinel.crop, (40, 16), (16, 28), (18, 18, 18), 5, cv2.LINE_AA, tipLength=0.25),
            call(sentinel.crop, (40, 16), (16, 28), (0, 233, 255), 2, cv2.LINE_AA, tipLength=0.25),
        ])
        cv2.imencode.assert_called_once_with(".png", sentinel.crop)


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.video = self.directory / "Angry Birds #1.mp4"
        self.video.touch()
        self.output = self.directory / "output" / "attempt"

    @patch("reporting.render_pull_preview", side_effect=[b"marked pull", None])
    def test_shows_pull_controls_with_and_without_a_preview_and_falls_back_to_launch(self, render):
        pixels = PullPixels((40, 30), (20, 35))
        latest = self.directory / "last_stretch.png"
        unreadable = self.directory / "unreadable.png"
        shots = rank_shots([
            ShotScore(1, 4.0, 0, 300, 300),
            ShotScore(2, 8.0, 300, 500, 200),
            ShotScore(3, 12.0, 500, 600, 100),
        ], launches=[
            LaunchEvent(4.0, 3.5, PullSample(3.9, (-1, 0.25), pixels)),
            LaunchEvent(8.0, 7.5, PullSample(7.9, (-2, -2), pixels)),
            LaunchEvent(12.0),
        ])

        html_path, _ = write_report(
            shots, self.video, self.output, pull_frames={3.9: latest, 7.9: unreadable},
            pull_reference_fork_widths=2,
        )

        html = html_path.read_text(encoding="utf-8")
        self.assertIn('src="pull-1.png"', html)
        self.assertIn('data-time="3.500000" aria-label="Watch the pull for shot 1"', html)
        self.assertIn('data-time="7.500000" aria-label="Watch the pull for shot 2"', html)
        self.assertIn('data-time="12.000000" aria-label="Watch launch for shot 3"', html)
        self.assertEqual(html.count('<button '), 3)
        self.assertIn('<td>00:04.00</td>', html)
        self.assertNotIn('data-time="4.000000"', html)
        self.assertEqual(html.count("Pull preview unavailable"), 2)
        self.assertIn("Pull angle 14° below horizontal", html)
        self.assertIn("Pull angle 45° above horizontal", html)
        self.assertIn("Stretch 1.03 fork widths", html)
        self.assertIn("2-fork-width reference", html)
        self.assertIn('<meter min="0" max="100" value="52"', html)
        self.assertIn('<meter min="0" max="100" value="100"', html)
        self.assertEqual(html.count("<meter "), 2)
        self.assertEqual(html.count("Pull measurements unavailable"), 1)
        self.assertEqual({path.name for path in self.output.glob("pull-*.png")}, {"pull-1.png"})
        self.assertEqual((self.output / "pull-1.png").read_bytes(), b"marked pull")
        self.assertEqual(render.call_args_list, [call(latest, pixels), call(unreadable, pixels)])
        structured = json.loads((self.output / "results.json").read_text(encoding="utf-8"))
        self.assertEqual(structured["video"], "../../Angry%20Birds%20%231.mp4")
        first, second, third = structured["shots"]
        self.assertEqual((first["preview"], first["angle_degrees"], first["power_percent"]), ("pull-1.png", 14, 52))
        self.assertEqual((second["preview"], second["angle_degrees"], second["power_percent"]), (None, -45, 100))
        self.assertIsNone(third["pull_start_seconds"])

    def test_report_still_shows_angle_and_distance_without_a_power_reference(self):
        shot = ShotScore(1, 4.0, 0, 100, 100)
        event = LaunchEvent(4.0, 3.5, PullSample(3.9, (-1, 0)))

        html_path, _ = write_report(rank_shots([shot], launches=[event]), self.video, self.output)

        html = html_path.read_text(encoding="utf-8")
        self.assertIn("Pull angle 0° (straight left)", html)
        self.assertIn("Stretch 1.00 fork widths", html)
        self.assertIn("Power reference unavailable", html)
        self.assertNotIn("<meter ", html)

    def test_reports_agree_on_ranking_points_and_uncertain_shots(self):
        shots = rank_shots([
            ShotScore(1, 4.666667, 0, 2830, 2830),
            ShotScore(2, 13.0, 2830, 15970, 13140),
            ShotScore(3, 17.8, 15970, None, None, issue="Unreadable <score>, unstable"),
        ])
        html_path, csv_path = write_report(iter(shots), self.video, self.output)

        self.assertEqual((html_path.name, csv_path.name), ("report.html", "shots.csv"))
        with csv_path.open(newline="", encoding="utf-8") as csv_file:
            rows = list(csv.DictReader(csv_file))
        self.assertEqual([row["shot_number"] for row in rows], ["2", "1", "3"])
        self.assertEqual(rows[0], {
            "rank": "1", "shot_number": "2", "launch_time_seconds": "13.000000",
            "score_before": "2830", "score_after": "15970", "points_added": "13140",
            "share_percent": "82.3", "issue": "",
        })
        self.assertEqual(rows[2]["rank"], "")
        self.assertEqual(rows[2]["points_added"], "")
        self.assertEqual(rows[2]["share_percent"], "")
        self.assertEqual(rows[2]["issue"], "Unreadable <score>, unstable")

        html = html_path.read_text(encoding="utf-8")
        self.assertIn('src="../../Angry%20Birds%20%231.mp4"', html)
        self.assertIn('href="shots.csv"', html)
        self.assertLess(html.index('data-time="13.000000"'), html.index('data-time="4.666667"'))
        self.assertIn('data-time="17.800000"', html)
        self.assertIn(">13,140</td>", html)
        self.assertIn(">82.3%</td>", html)
        self.assertIn("Unreadable &lt;score&gt;, unstable", html)
        self.assertNotIn("Unreadable <score>", html)

    def test_playback_boundaries_follow_the_video_order_and_preserve_unknown_scores(self):
        shots = rank_shots([
            ShotScore(1, 4, 0, 100, 100, score_after_seconds=7.9),
            ShotScore(2, 8, 100, 300, 200, score_after_seconds=10.8),
            ShotScore(3, 12, 300, None, None),
        ], launches=[LaunchEvent(8, 7)])
        write_report(shots, self.video, self.output)

        result = json.loads((self.output / "results.json").read_text(encoding="utf-8"))
        self.assertEqual([(row["shot_number"], row["playback_end_seconds"]) for row in result["shots"]], [
            (2, 10.8), (1, 7), (3, None),
        ])
        self.assertIsNone(result["shots"][2]["points_added"])
        self.assertIsNone(result["shots"][2]["preview"])

    def test_empty_report_and_existing_output(self):
        html_path, csv_path = write_report([], self.video, self.output)
        self.assertIn("No launches detected.", html_path.read_text(encoding="utf-8"))
        with csv_path.open(newline="", encoding="utf-8") as csv_file:
            self.assertEqual(list(csv.DictReader(csv_file)), [])
        self.assertEqual(json.loads((self.output / "results.json").read_text())["shots"], [])

        saved_html = html_path.read_bytes()
        with self.assertRaises(FileExistsError):
            write_report([], self.video, self.output)
        self.assertEqual(html_path.read_bytes(), saved_html)

    def test_missing_video_does_not_create_a_report_directory(self):
        with self.assertRaises(FileNotFoundError):
            write_report([], self.directory / "missing.mp4", self.output)
        self.assertFalse(self.output.exists())
