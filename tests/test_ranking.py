import unittest
from unittest.mock import Mock

from launch_detection import LaunchEvent, PullSample
from ranking import RankedShot, rank_shots
from scoring import ShotScore


class ShotRankingTests(unittest.TestCase):
    def test_keeps_the_right_launch_when_ranking_changes_the_shot_order(self):
        first = ShotScore(1, 4.0, 0, 100, 100)
        second = ShotScore(2, 12.0, 100, 500, 400)
        uncertain = ShotScore(3, 17.0, 500, None, None)
        first_launch = LaunchEvent(4.0, 3.8, PullSample(3.9, (-1, 0.5)))
        second_launch = LaunchEvent(12.0, 11.8, PullSample(11.9, (-2, 0)))
        third_launch = LaunchEvent(17.0)
        read_launches = Mock(return_value=[first_launch, third_launch, second_launch])

        ranked = rank_shots([first, second, uncertain], launches=read_launches())

        self.assertEqual([(row.shot, row.launch) for row in ranked], [
            (second, second_launch), (first, first_launch), (uncertain, third_launch),
        ])

    def test_ranks_verified_shots_and_calculates_their_shares(self):
        first = ShotScore(1, 4.67, 0, 12000, 12000)
        second = ShotScore(2, 13.0, 12000, 30000, 18000)
        third = ShotScore(3, 17.8, 30000, 36000, 6000)
        fourth = ShotScore(4, 25.67, 36000, None, None, issue="Unstable ending score")

        self.assertEqual(rank_shots(iter([first, second, fourth, third])), [
            RankedShot(second, 1, 0.5),
            RankedShot(first, 2, 1 / 3),
            RankedShot(third, 3, 1 / 6),
            RankedShot(fourth, None, None),
        ])

    def test_ties_share_a_rank_and_keep_launch_order(self):
        early = ShotScore(1, 4.67, 0, 2, 2)
        winner = ShotScore(2, 13.0, 2, 6, 4)
        late = ShotScore(3, 17.8, 6, 8, 2)
        zero = ShotScore(4, 25.67, 8, 8, 0)

        self.assertEqual(rank_shots([late, zero, winner, early]), [
            RankedShot(winner, 1, 0.5),
            RankedShot(early, 2, 0.25),
            RankedShot(late, 2, 0.25),
            RankedShot(zero, 4, 0.0),
        ])

    def test_leaves_shares_empty_when_the_verified_total_is_zero(self):
        first = ShotScore(1, 4.67, 0, 0, 0)
        second = ShotScore(2, 13.0, 0, 0, 0)
        self.assertEqual(rank_shots([second, first]), [RankedShot(first, 1, None), RankedShot(second, 1, None)])

    def test_keeps_uncertain_shots_in_launch_order_without_a_rank(self):
        first = ShotScore(1, 4.67, None, None, None, issue="Unreadable score")
        second = ShotScore(2, 13.0, None, None, None, issue="Unknown bonus boundary")
        self.assertEqual(rank_shots([second, first]), [RankedShot(first, None, None), RankedShot(second, None, None)])
        self.assertEqual(rank_shots([]), [])
