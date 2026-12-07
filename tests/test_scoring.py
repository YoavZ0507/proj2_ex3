import unittest
from unittest.mock import Mock, call

from scoring import ShotScore, measure_shot, measure_shots, points_added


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

    def test_measure_shots_reuses_one_boundary_reading_and_keeps_small_gains(self):
        reader = Mock(side_effect=[15970, 15971, 15973, 15973])

        self.assertEqual(measure_shots(iter([17.8, 25.67, 34.0]), 42.0, reader), [
            ShotScore(1, 17.8, 15970, 15971, 1),
            ShotScore(2, 25.67, 15971, 15973, 2),
            ShotScore(3, 34.0, 15973, 15973, 0),
        ])
        self.assertEqual(reader.call_args_list, [call(17.8), call(25.67), call(34.0), call(42.0)])

    def test_measure_shots_rejects_even_a_one_point_decrease(self):
        reader = Mock(side_effect=[15970, 15971, 15970])

        with self.assertRaisesRegex(ValueError, r"Shot 2 \(15971 -> 15970\): The score decreased"):
            measure_shots([17.8, 25.67, 34.0], 42.0, reader)
        self.assertEqual(reader.call_args_list, [call(17.8), call(25.67), call(34.0)])

    def test_measure_shots_validates_boundaries_before_reading(self):
        reader = Mock()
        for launches, end in [
            ([12, 4], 17), ([4, 4], 17), ([4, 12], 12), ([-1], 12),
            ([float("nan")], 12), ([4], float("inf")),
        ]:
            with self.subTest(launches=launches, end=end):
                with self.assertRaisesRegex(ValueError, "Shot boundaries"):
                    measure_shots(launches, end, reader)
        self.assertEqual(measure_shots([], 12, reader), [])
        reader.assert_not_called()
