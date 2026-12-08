import unittest
from unittest.mock import Mock

from launch_detection import (
    LaunchEvent,
    LaunchObservation,
    PullSample,
    SlingshotState,
    detect_launch_events,
    detect_launches,
)


class LaunchEventTests(unittest.TestCase):
    def test_pull_angle_uses_screen_axes_and_has_no_direction_at_the_origin(self):
        for offset, expected in [((1, 0), 0), ((0, -1), 90), ((-1, 0), 180), ((0, 1), 270), ((0, 0), None)]:
            with self.subTest(offset=offset):
                self.assertEqual(PullSample(0, offset).angle_degrees, expected)

    def test_keeps_the_first_stretch_and_the_last_known_position(self):
        states = SlingshotState
        read_observations = Mock(return_value=iter([
            LaunchObservation(4.2, states.READY),
            LaunchObservation(4.3, states.STRETCHED),
            LaunchObservation(4.4, states.STRETCHED, (-2.0, 0.4)),
            LaunchObservation(4.5, states.STRETCHED, (-1.0, -0.2)),
            LaunchObservation(4.6, states.STRETCHED),
            LaunchObservation(4.7, states.RELEASED, (2.0, -0.4)),
            LaunchObservation(4.8, states.RELEASED),
        ]))

        self.assertEqual(detect_launch_events(read_observations()), [
            LaunchEvent(4.7, 4.3, PullSample(4.5, (-1.0, -0.2))),
        ])

    def test_cancelled_and_completed_pulls_do_not_leak_into_the_next_launch(self):
        states = SlingshotState
        observations = [
            LaunchObservation(0, states.READY),
            LaunchObservation(1, states.STRETCHED, (-2.0, 0.4)),
            LaunchObservation(2, states.READY),
            LaunchObservation(3, states.RELEASED),
            LaunchObservation(4, states.READY),
            LaunchObservation(5, states.STRETCHED, (-1.0, 0.2)),
            LaunchObservation(6, states.RELEASED),
            LaunchObservation(7, states.READY),
            LaunchObservation(8, states.STRETCHED),
            LaunchObservation(9, states.RELEASED),
        ]

        self.assertEqual(detect_launch_events(observations), [
            LaunchEvent(3),
            LaunchEvent(6, 5, PullSample(5, (-1.0, 0.2))),
            LaunchEvent(9, 8),
        ])

    def test_retains_the_pull_sample_through_a_short_visibility_gap(self):
        states = SlingshotState
        held = [
            LaunchObservation(4.2, states.READY),
            LaunchObservation(4.4, states.STRETCHED, (-1.5, 0.5)),
            LaunchObservation(4.5, states.UNKNOWN),
        ]
        short_gap = [*held, LaunchObservation(4.6, states.RELEASED)]
        long_gap = [*held, LaunchObservation(4.9, states.RELEASED)]

        self.assertEqual(detect_launch_events(short_gap, unknown_grace_seconds=0.35), [
            LaunchEvent(4.6, 4.4, PullSample(4.4, (-1.5, 0.5))),
        ])
        self.assertEqual(detect_launch_events(long_gap, unknown_grace_seconds=0.35), [])


class LaunchDetectionTests(unittest.TestCase):
    def test_records_the_first_release_after_a_stretch(self):
        states = SlingshotState
        observations = [
            (4.2, states.READY),
            (4.4, states.STRETCHED),
            (4.5, states.STRETCHED),
            (4.6, states.RELEASED),
            (4.7, states.RELEASED),
        ]
        self.assertEqual(detect_launches(iter(observations)), [4.6])

    def test_ignores_incomplete_or_cancelled_attempts(self):
        states = SlingshotState
        for sequence in (
            (),
            (states.RELEASED,),
            (states.STRETCHED, states.RELEASED),
            (states.READY, states.STRETCHED, states.READY),
            (states.READY, states.STRETCHED, states.UNKNOWN, states.RELEASED),
            (states.READY, states.STRETCHED, states.UNKNOWN, states.STRETCHED, states.RELEASED),
        ):
            with self.subTest(sequence=sequence):
                self.assertEqual(detect_launches(enumerate(sequence)), [])

    def test_records_a_visible_release_when_the_stretch_was_not_sampled(self):
        states = SlingshotState
        self.assertEqual(detect_launches([(4.4, states.READY), (4.6, states.RELEASED)]), [4.6])

    def test_calibrated_grace_requires_a_release_within_a_short_visibility_gap(self):
        states = SlingshotState
        held = [(4.2, states.READY), (4.4, states.STRETCHED), (4.5, states.UNKNOWN)]
        self.assertEqual(detect_launches([*held, (4.6, states.RELEASED)], unknown_grace_seconds=0.35), [4.6])
        self.assertEqual(detect_launches([*held, (4.9, states.RELEASED)], unknown_grace_seconds=0.35), [])

    def test_requires_a_new_ready_observation_between_launches(self):
        states = SlingshotState
        observations = enumerate((
            states.READY,
            states.STRETCHED,
            states.RELEASED,
            states.STRETCHED,
            states.RELEASED,
            states.READY,
            states.STRETCHED,
            states.RELEASED,
        ))
        self.assertEqual(detect_launches(observations), [2, 7])

    def test_rejects_invalid_observation_times(self):
        for times in ((-1,), (0, 0), (1, 0), (float("nan"),), (float("inf"),)):
            with self.subTest(times=times):
                observations = ((seconds, SlingshotState.READY) for seconds in times)
                with self.assertRaisesRegex(ValueError, "Observation times"):
                    detect_launches(observations)
