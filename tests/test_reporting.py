import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from ranking import rank_shots
from reporting import write_report
from scoring import ShotScore


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.video = self.directory / "Angry Birds #1.mp4"
        self.video.touch()
        self.output = self.directory / "output" / "attempt"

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

    def test_empty_report_and_existing_output(self):
        html_path, csv_path = write_report([], self.video, self.output)
        self.assertIn("No launches detected.", html_path.read_text(encoding="utf-8"))
        with csv_path.open(newline="", encoding="utf-8") as csv_file:
            self.assertEqual(list(csv.DictReader(csv_file)), [])

        saved_html = html_path.read_bytes()
        with self.assertRaises(FileExistsError):
            write_report([], self.video, self.output)
        self.assertEqual(html_path.read_bytes(), saved_html)

    def test_missing_video_does_not_create_a_report_directory(self):
        with self.assertRaises(FileNotFoundError):
            write_report([], self.directory / "missing.mp4", self.output)
        self.assertFalse(self.output.exists())
