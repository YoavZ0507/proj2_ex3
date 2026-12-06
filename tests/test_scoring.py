import unittest
from unittest.mock import Mock, call

from scoring import measure_shot, points_added


class ScoringTests(unittest.TestCase):
    def test_points_added(self):
        for before, after, expected in [(0, 13140, 13140), (13140, 15970, 2830), (500, 500, 0)]:
            with self.subTest(before=before, after=after):
                self.assertEqual(points_added(before, after), expected)
        for before, after in [(900, 100), (-1, 100)]:
            with self.subTest(before=before, after=after):
                with self.assertRaises(ValueError):
                    points_added(before, after)

    def test_measure_shot_reads_both_samples_in_order(self):
        reader = Mock(side_effect=[0, 13140])
        self.assertEqual(
            measure_shot(4, 12, reader),
            {"score_before": 0, "score_after": 13140, "points_added": 13140},
        )
        self.assertEqual(reader.call_args_list, [call(4), call(12)])

    def test_measure_shot_reports_read_failure(self):
        reader = Mock(side_effect=[0, ValueError("Unreadable score")])
        with self.assertRaisesRegex(ValueError, "Unreadable score"):
            measure_shot(4, 12, reader)

    def test_measure_shot_rejects_invalid_times_before_reading(self):
        reader = Mock()
        for before, after in [(-1, 12), (12, 12), (20, 12), (0, float("inf")), (float("nan"), 12)]:
            with self.subTest(before=before, after=after):
                with self.assertRaisesRegex(ValueError, "Sample times"):
                    measure_shot(before, after, reader)
        reader.assert_not_called()
