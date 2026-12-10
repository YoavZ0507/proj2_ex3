import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, Mock, call, patch, sentinel

from launch_calibration import BirdReference, CalibratedBirdLocator, read_calibration
from launch_detection import PullPixels, PullSample, SlingshotState, detect_launches
from slingshot_classifier import BirdMatch, BirdPosition, OpenCVBirdLocator, SlingshotClassifier, SlingshotReading


class SlingshotClassifierTests(unittest.TestCase):
    def test_detailed_reading_pairs_the_state_with_the_selected_stretched_bird(self):
        states = SlingshotState
        ready = BirdMatch(BirdPosition("red", 0, 0), states.READY, 0.9)
        wrong_bird = BirdMatch(BirdPosition("yellow", -2, 0.4), states.STRETCHED, 0.99)
        pixels = PullPixels((40, 35), (15, 45))
        stretched = BirdMatch(BirdPosition("red", -1.25, 0.5, pixels), states.STRETCHED, 0.92)
        released = BirdMatch(BirdPosition("red", 1.5, -0.2), states.RELEASED, 0.91)
        locate = Mock(side_effect=[[ready], [wrong_bird, stretched], [released], None])
        classifier = SlingshotClassifier(locate)
        frames = [sentinel.ready, sentinel.stretched, sentinel.released, sentinel.occluded]

        self.assertEqual([classifier.observe_pull(frame) for frame in frames], [
            SlingshotReading(states.READY),
            SlingshotReading(states.STRETCHED, (-1.25, 0.5), pixels),
            SlingshotReading(states.RELEASED),
            SlingshotReading(states.UNKNOWN),
        ])
        self.assertEqual(locate.call_args_list, [call(frame) for frame in frames])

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
    def test_camera_motion_does_not_change_the_bird_offset_or_pull_geometry(self):
        fork = Mock(shape=(10, 20))
        bird = Mock(shape=(6, 6))
        first = MagicMock(ndim=2, shape=(100, 200))
        second = MagicMock(ndim=2, shape=(100, 200))
        first.__getitem__.return_value.shape = (70, 130)
        second.__getitem__.return_value.shape = (80, 140)
        cv2 = Mock()
        cv2.minMaxLoc.side_effect = [
            (0, 0.9, (0, 0), (30, 35)),
            (0, 0.9, (0, 0), (7, 47)),
            (0, 0.9, (0, 0), (60, 50)),
            (0, 0.9, (0, 0), (17, 57)),
        ]

        with patch.dict(sys.modules, {"cv2": cv2}):
            locate = OpenCVBirdLocator(fork, {"red": bird})
            for seconds, frame in enumerate((first, second)):
                with self.subTest(seconds=seconds):
                    position = locate(frame)
                    expected = [PullPixels((40, 40), (10, 50)), PullPixels((70, 55), (40, 65))]
                    self.assertEqual(position, BirdPosition("red", -1.5, 0.5, expected[seconds]))
                    sample = PullSample(seconds, (position.x, position.y))
                    self.assertAlmostEqual(sample.distance_fork_widths, 1.581139, places=6)
                    self.assertAlmostEqual(sample.angle_degrees, 198.434949, places=6)

        first.__getitem__.assert_called_once_with((slice(0, 70), slice(0, 130)))
        second.__getitem__.assert_called_once_with((slice(5, 85), slice(20, 160)))

    def test_does_not_search_for_a_bird_when_the_fork_match_is_weak(self):
        cv2 = Mock()
        cv2.minMaxLoc.return_value = (0, 0.6, (0, 0), (30, 35))
        locate = OpenCVBirdLocator(Mock(shape=(10, 20)), {"red": Mock(shape=(6, 6))})

        with patch.dict(sys.modules, {"cv2": cv2}):
            self.assertIsNone(locate(Mock(ndim=2, shape=(100, 200))))

        cv2.matchTemplate.assert_called_once()


class CalibratedBirdLocatorTests(unittest.TestCase):
    def test_requires_a_consistent_scaled_fork_and_resets_on_a_standard_match(self):
        frame = Mock(shape=(100, 200))
        fork = Mock(shape=(20, 20))
        resized = Mock(shape=(15, 15))
        locate = CalibratedBirdLocator(fork, [], (8, 8), 100)
        hits = iter([(0.8, 34, 34), (0.8, 100, 34), (0.8, 101, 34), (0.8, 102, 34)])

        def match(image, template):
            return next(hits) if template is resized else None

        with patch("launch_calibration.FORK_FALLBACK_SCALES", (0.75,)), patch.object(
            CalibratedBirdLocator, "_resize_template", return_value=resized,
        ) as resize, patch.object(OpenCVBirdLocator, "_match", side_effect=match) as find:
            for _ in range(3):
                self.assertIsNone(locate._find_fork(frame))
            result = locate._find_fork(frame)
            self.assertEqual((result.x, result.y, result.scale), (102, 34, 0.75))
            resize.assert_called_once_with(fork, 0.75)
            find.reset_mock(side_effect=True)
            find.return_value = (0.9, 35, 34)
            self.assertEqual(locate._find_fork(frame).scale, 1.0)
            find.assert_called_once_with(frame, fork)
            find.side_effect = lambda image, template: (0.8, 102, 34) if template is resized else None
            self.assertIsNone(locate._find_fork(frame))

    def test_fallback_scales_the_bird_template_and_the_fork_anchor(self):
        import numpy as np

        frame = np.zeros((100, 200), dtype=np.uint8)
        fork, scaled_fork = Mock(shape=(20, 20)), Mock(shape=(15, 15))
        bird, scaled_bird = Mock(shape=(8, 8)), Mock(shape=(6, 6))
        locate = CalibratedBirdLocator(fork, [BirdReference("red", SlingshotState.STRETCHED, bird)], (8, 8), 100)
        cv2 = Mock()
        cv2.matchTemplate.return_value = np.zeros((61, 90), dtype=np.float32)
        cv2.minMaxLoc.return_value = (0, 0.92, (0, 0), (20, 41))

        with patch.dict(sys.modules, {"cv2": cv2}), patch("launch_calibration.FORK_FALLBACK_SCALES", (0.75,)), patch.object(
            CalibratedBirdLocator, "_resize_template", side_effect=[scaled_fork, scaled_bird],
        ) as resize, patch.object(
            OpenCVBirdLocator, "_match", side_effect=lambda image, template: (0.8, 34, 34) if template is scaled_fork else None,
        ):
            self.assertEqual(locate(frame), [])
            self.assertEqual(locate(frame), [])
            match, = locate(frame)
            self.assertEqual(locate(frame), [match])

        self.assertEqual(resize.call_args_list, [call(fork, 0.75), call(bird, 0.75)])
        self.assertIs(cv2.matchTemplate.call_args.args[1], scaled_bird)
        self.assertEqual(match.position, BirdPosition("red", -1, 0.4, PullPixels((40, 40), (25, 46))))

    def test_read_calibration_accepts_an_optional_positive_pull_reference(self):
        directory = Path(self.enterContext(TemporaryDirectory()))
        profile = directory / "profile.json"
        frame = MagicMock(shape=(100, 120))
        frame.__getitem__.return_value.shape = (10, 20)
        read_image = Mock(return_value=frame)
        reference = {"frame": "frame.png", "box": [0, 0, 20, 10]}
        data = {
            "fps": 15, "max_gap_frames": 5,
            "fork": {**reference, "anchor": [10, 5]},
            "birds": [{**reference, "kind": "red", "state": "STRETCHED"}],
        }

        profile.write_text(json.dumps(data))
        self.assertIsNone(read_calibration(profile, directory, read_image).pull_reference_fork_widths)
        profile.write_text(json.dumps({**data, "pull_reference_fork_widths": 2.56}))
        self.assertEqual(read_calibration(profile, directory, read_image).pull_reference_fork_widths, 2.56)
        for invalid in (0, -1, True, "2.56", float("inf")):
            with self.subTest(invalid=invalid):
                profile.write_text(json.dumps({**data, "pull_reference_fork_widths": invalid}))
                with self.assertRaisesRegex(ValueError, "pull reference must be finite and positive"):
                    read_calibration(profile, directory, read_image)

    def test_maps_the_fork_and_bird_back_to_the_original_frame_after_resizing(self):
        frame = Mock(shape=(300, 400))
        resized = MagicMock(shape=(100, 133))
        resized.__getitem__.return_value.shape = (75, 130)
        cv2 = Mock()
        cv2.resize.return_value = resized
        cv2.matchTemplate.return_value.shape = (70, 125)
        cv2.minMaxLoc.return_value = (0, 0.92, (0, 0), (7, 47))
        numpy = Mock()
        axis = MagicMock()
        for operation in ("__add__", "__sub__", "__truediv__", "__getitem__", "__le__", "__ge__"):
            getattr(axis, operation).return_value = axis
        numpy.arange.return_value = numpy.abs.return_value = axis
        axis.__and__.return_value.any.return_value = True
        stretched = BirdReference("red", SlingshotState.STRETCHED, Mock(shape=(6, 6)))
        locate = CalibratedBirdLocator(Mock(shape=(10, 20)), [stretched], (10, 5), 100)

        with patch.dict(sys.modules, {"cv2": cv2, "numpy": numpy}), patch.object(
            OpenCVBirdLocator, "_match", return_value=(0.9, 30, 35),
        ):
            match, = locate(frame)

        cv2.resize.assert_called_once_with(frame, (133, 100))
        self.assertEqual((match.position.x, match.position.y), (-1.5, 0.5))
        self.assertAlmostEqual(match.position.pixels.fork[0], 16000 / 133)
        self.assertAlmostEqual(match.position.pixels.bird[0], 4000 / 133)
        self.assertEqual((match.position.pixels.fork[1], match.position.pixels.bird[1]), (120, 150))
