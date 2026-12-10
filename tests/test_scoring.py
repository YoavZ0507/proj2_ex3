from pathlib import Path
import unittest
from unittest.mock import Mock, call

from scoring import ShotScore, measure_shot, measure_shots, measure_verified_shots, points_added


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


class VerifiedScoringTests(unittest.TestCase):
    def score_with(self, launches, readings, bonus=None):
        frames = [(Path(f"{time}.png"), time) for time in readings]
        reader = Mock(side_effect=lambda path, time: readings[time])
        scores = measure_verified_shots(launches, frames, reader, bonus_start_seconds=bonus)
        return scores, reader

    def test_uses_the_latest_stable_score_for_both_shots_and_excludes_the_bonus(self):
        readings = {
            3.8: 0, 3.9: 0, 4.0: 0,
            11.7: 12500, 11.8: 13140, 11.9: 13140, 11.95: None, 12.0: 13140,
            16.8: 15700, 16.9: 15970, 16.95: 15970, 17.0: 25970, 17.1: 35970,
        }
        scores, reader = self.score_with([4, 12], readings, 17)

        self.assertEqual(scores, [
            ShotScore(1, 4, 0, 13140, 13140, score_before_seconds=3.9, score_after_seconds=11.9),
            ShotScore(2, 12, 13140, 15970, 2830, score_before_seconds=11.9, score_after_seconds=16.95),
        ])
        self.assertEqual([entry.args[1] for entry in reader.call_args_list], [
            3.9, 3.8, 11.95, 11.9, 11.8, 16.95, 16.9,
        ])

    def test_marks_shots_next_to_an_unstable_boundary_and_continues_after_it(self):
        readings = {
            3.8: 0, 3.9: 0,
            11.8: 13138, 11.9: 13139,
            16.8: 15970, 16.9: 15970,
            25.8: 15971, 25.9: 15971,
        }
        scores, _ = self.score_with([4, 12, 17], readings, 26)

        self.assertEqual([shot.points_added for shot in scores], [None, None, 1])
        self.assertIn("After: The latest readable scores disagree", scores[0].issue)
        self.assertIn("Before: The latest readable scores disagree", scores[1].issue)
        self.assertIsNone(scores[2].issue)

    def test_marks_even_a_confirmed_one_point_decrease_as_uncertain(self):
        readings = {3.8: 15971, 3.9: 15971, 11.8: 15970, 11.9: 15970}
        scores, _ = self.score_with([4], readings, 12)

        self.assertEqual(scores[0].launch_time_seconds, 4)
        self.assertEqual(scores[0].score_before, 15971)
        self.assertIsNone(scores[0].points_added)
        self.assertIn("The score decreased from 15971 to 15970", scores[0].issue)

    def test_reads_at_most_five_recent_samples_and_requires_a_known_final_boundary(self):
        readings = {3.1: 0, 3.64: 0, 3.7: None, 3.75: None, 3.8: None, 3.85: None, 3.9: 0, 5.0: 10000}
        scores, reader = self.score_with([4], readings)

        self.assertEqual([entry.args[1] for entry in reader.call_args_list], [3.9, 3.85, 3.8, 3.75, 3.7])
        self.assertIsNone(scores[0].score_before)
        self.assertIsNone(scores[0].score_after)
        self.assertIn("Fewer than two readable scores", scores[0].issue)
        self.assertIn("The start of the end-of-level bonus is unknown", scores[0].issue)

    def test_uses_the_complete_nondecreasing_primary_sequence_without_calling_the_alternate(self):
        boundaries = [4, 8, 12]
        frames = [(Path("frame.png"), boundary - offset) for boundary in boundaries for offset in (0.2, 0.1)]
        primary = Mock(side_effect=[0, 0, 13140, 13140, 13140, 13140])
        alternate = Mock(return_value=13190)

        shots = measure_verified_shots([4, 8], frames, primary, bonus_start_seconds=12,
                                       alternate_read_score=alternate)

        self.assertEqual([shot.points_added for shot in shots], [13140, 0])
        alternate.assert_not_called()

    def test_combines_ocr_candidates_without_forcing_an_ambiguous_final_score(self):
        boundaries = [7.5, 14.5, 19.6, 28.2, 53.0]
        frames = [(Path(f"{boundary}-{offset}.png"), boundary - offset)
                  for boundary in boundaries for offset in (0.2, 0.1)]
        primary = Mock(side_effect=[None, None, 73900, 73900, 16310, 16310, 35920, 35920, 52750, 52750])
        alternate = Mock(side_effect=[None, None, 13900, 13900, 16310, 16310, 85920, 85920, 52780, 52780])

        shots = measure_verified_shots(boundaries[:-1], frames, primary, bonus_start_seconds=boundaries[-1],
                                       alternate_read_score=alternate)

        self.assertEqual([shot.points_added for shot in shots], [None, 2410, 19610, None])
        self.assertEqual([shot.score_before for shot in shots], [None, 13900, 16310, 35920])
        self.assertIn("ambiguous", shots[-1].issue)

    def test_falls_back_when_only_a_primary_boundary_is_missing(self):
        frames = [(Path("frame.png"), time) for time in (3.8, 3.9, 11.8, 11.9)]
        primary = Mock(side_effect=[None, None, 100, 100])
        alternate = Mock(side_effect=[0, 0, 100, 100])

        shot, = measure_verified_shots([4], frames, primary, bonus_start_seconds=12,
                                        alternate_read_score=alternate)

        self.assertEqual((shot.score_before, shot.score_after, shot.points_added), (0, 100, 100))
        self.assertEqual(alternate.call_count, 4)

    def test_a_repeated_outlier_does_not_poison_later_boundaries(self):
        boundaries = [4, 8, 12, 16, 20]
        frames = [(Path("frame.png"), boundary - offset) for boundary in boundaries for offset in (0.2, 0.1)]
        primary = Mock(side_effect=[0, 0, 700, 700, 100, 100, 200, 200, 300, 300])
        alternate = Mock(return_value=None)

        shots = measure_verified_shots(boundaries[:-1], frames, primary, bonus_start_seconds=20,
                                       alternate_read_score=alternate)

        self.assertEqual([shot.points_added for shot in shots], [None, None, 100, 100])
        self.assertIsNone(shots[0].score_after)
