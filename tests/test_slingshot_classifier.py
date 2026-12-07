import sys
import unittest
from unittest.mock import MagicMock, Mock, patch, sentinel

from launch_detection import SlingshotState, detect_launches
from slingshot_classifier import BirdPosition, OpenCVBirdLocator, SlingshotClassifier


class SlingshotClassifierTests(unittest.TestCase):
    def test_reports_a_launch_even_when_no_frame_shows_the_stretch(self):
        ready = BirdPosition("red", 0, 0)
        flight = BirdPosition("red", 1.5, -0.2)
        locate = Mock(side_effect=[ready, flight, flight])
        classifier = SlingshotClassifier(locate)
        frames = [sentinel.loaded_frame, sentinel.release_frame, sentinel.flight_frame]
        states = [classifier.observe(frame) for frame in frames]

        self.assertEqual(states, [SlingshotState.READY, SlingshotState.RELEASED, SlingshotState.UNKNOWN])
        self.assertEqual(detect_launches(zip([4.467, 4.533, 4.6], states)), [4.533])
        self.assertEqual(locate.call_count, 3)

    def test_distinguishes_release_from_returning_a_stretched_bird(self):
        ready = BirdPosition("yellow", 0.1, 0)
        stretched = BirdPosition("yellow", -1.2, 0.3)
        flight = BirdPosition("yellow", 1.3, -0.4)
        states = SlingshotState
        for end, expected in [(flight, states.RELEASED), (ready, states.READY)]:
            with self.subTest(end=end):
                classifier = SlingshotClassifier(Mock(side_effect=[ready, stretched, end]))
                observations = [classifier.observe(sentinel.frame) for _ in range(3)]
                self.assertEqual(observations, [states.READY, states.STRETCHED, expected])

    def test_visibility_loss_or_a_different_bird_does_not_signal_release(self):
        ready = BirdPosition("red", 0, 0)
        flight = BirdPosition("red", 1.5, -0.2)
        for sequence in ([ready, None, flight], [ready, BirdPosition("blue", 1.5, -0.2)], [flight]):
            with self.subTest(sequence=sequence):
                classifier = SlingshotClassifier(Mock(side_effect=sequence))
                states = [classifier.observe(sentinel.frame) for _ in sequence]
                self.assertNotIn(SlingshotState.RELEASED, states)

    def test_calibrated_classifier_requires_visible_forward_motion_after_a_gap(self):
        ready = BirdPosition("red", 0, 0)
        flight = BirdPosition("red", 1.5, -0.2)
        for gap, expected in [(2, SlingshotState.RELEASED), (5, SlingshotState.UNKNOWN)]:
            with self.subTest(gap=gap):
                sequence = [ready, *([None] * gap), flight]
                classifier = SlingshotClassifier(Mock(side_effect=sequence), max_gap_frames=5)
                states = [classifier.observe(sentinel.frame) for _ in sequence]
                self.assertEqual(states, [SlingshotState.READY, *([SlingshotState.UNKNOWN] * gap), expected])


class OpenCVBirdLocatorTests(unittest.TestCase):
    def test_camera_motion_does_not_change_the_bird_position_relative_to_the_fork(self):
        fork = Mock(shape=(10, 20))
        bird = Mock(shape=(6, 6))
        first = MagicMock(ndim=2, shape=(100, 200))
        second = MagicMock(ndim=2, shape=(100, 200))
        first.__getitem__.return_value.shape = (70, 130)
        second.__getitem__.return_value.shape = (80, 140)
        cv2 = Mock()
        cv2.minMaxLoc.side_effect = [
            (0, 0.9, (0, 0), (30, 35)),
            (0, 0.9, (0, 0), (37, 37)),
            (0, 0.9, (0, 0), (60, 50)),
            (0, 0.9, (0, 0), (47, 47)),
        ]

        with patch.dict(sys.modules, {"cv2": cv2}):
            locate = OpenCVBirdLocator(fork, {"red": bird})
            self.assertEqual(locate(first), BirdPosition("red", 0, 0))
            self.assertEqual(locate(second), BirdPosition("red", 0, 0))

        first.__getitem__.assert_called_once_with((slice(0, 70), slice(0, 130)))
        second.__getitem__.assert_called_once_with((slice(5, 85), slice(20, 160)))

    def test_does_not_search_for_a_bird_when_the_fork_match_is_weak(self):
        cv2 = Mock()
        cv2.minMaxLoc.return_value = (0, 0.6, (0, 0), (30, 35))
        locate = OpenCVBirdLocator(Mock(shape=(10, 20)), {"red": Mock(shape=(6, 6))})

        with patch.dict(sys.modules, {"cv2": cv2}):
            self.assertIsNone(locate(Mock(ndim=2, shape=(100, 200))))

        cv2.matchTemplate.assert_called_once()
