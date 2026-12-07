import unittest

from launch_detection import SlingshotState, detect_launches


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
