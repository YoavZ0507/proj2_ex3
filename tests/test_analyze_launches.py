from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, call, patch, sentinel

from analyze_launches import analyze_frames, analyze_launch_events, main
from launch_detection import LaunchEvent, PullSample, SlingshotState
from slingshot_classifier import BirdPosition, SlingshotClassifier, SlingshotReading


class AnalyzeFramesTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.manifest = self.directory / "frames.csv"

    def test_passes_timed_offsets_and_retains_stretched_readings_without_an_offset(self):
        self.manifest.write_text(
            "frame,timestamp_seconds\na.png,40.0\nb.png,40.2\nc.png,40.3\nd.png,40.4\n"
            "e.png,40.5\nf.png,41.0\ng.png,41.2\nh.png,41.3\n", encoding="utf-8",
        )
        states = SlingshotState
        classify = Mock(side_effect=[
            SlingshotReading(states.READY),
            SlingshotReading(states.STRETCHED, (-1.5, 0.5)),
            SlingshotReading(states.STRETCHED, (-1.0, 0.25)),
            SlingshotReading(states.STRETCHED),
            SlingshotReading(states.RELEASED),
            SlingshotReading(states.READY),
            SlingshotReading(states.STRETCHED),
            SlingshotReading(states.RELEASED),
        ])

        self.assertEqual(analyze_launch_events(self.manifest, Mock(return_value=sentinel.frame), classify), [
            LaunchEvent(40.5, 40.2, PullSample(40.3, (-1.0, 0.25))),
            LaunchEvent(41.3, 41.2),
        ])

    def test_real_classifier_and_interpreter_handle_launches_with_and_without_a_pull(self):
        self.manifest.write_text(
            "frame,timestamp_seconds\na.png,2.0\nb.png,2.1\nc.png,2.2\nd.png,2.3\n"
            "e.png,2.4\nf.png,3.0\ng.png,3.1\n", encoding="utf-8",
        )
        frames = [sentinel.loaded, sentinel.initial_pull, sentinel.adjusted_pull, sentinel.occluded,
                  sentinel.release, sentinel.next_loaded, sentinel.next_release]
        ready = BirdPosition("red", 0, 0)
        flying = BirdPosition("red", 1.5, -0.5)
        locate = Mock(side_effect=[
            ready, BirdPosition("red", -2, 0.4), BirdPosition("red", -1, -1), None, flying, ready, flying,
        ])
        classifier = SlingshotClassifier(locate, max_gap_frames=2)

        launches = analyze_launch_events(
            self.manifest, Mock(side_effect=frames), classifier.observe_pull, unknown_grace_seconds=0.25,
        )

        self.assertEqual(launches, [LaunchEvent(2.4, 2.1, PullSample(2.2, (-1, -1))), LaunchEvent(3.1)])
        sample = launches[0].last_stretched_sample
        self.assertAlmostEqual(sample.distance_fork_widths, 1.414214, places=6)
        self.assertEqual(sample.angle_degrees, 135)
        self.assertEqual(locate.call_args_list, [call(frame) for frame in frames])

    def test_passes_the_manifest_times_and_mocked_states_to_the_real_interpreter(self):
        self.manifest.write_text(
            "frame,timestamp_seconds\nframe_000.png,40.733333\n"
            "frame_001.png,40.800000\nframe_002.png,40.866667\n",
            encoding="utf-8",
        )
        read = Mock(side_effect=[sentinel.ready, sentinel.release, sentinel.repeated_release])
        classify = Mock(side_effect=[SlingshotState.READY, SlingshotState.RELEASED, SlingshotState.RELEASED])

        self.assertEqual(analyze_frames(self.manifest, read, classify), [40.8])
        self.assertEqual(read.call_args_list, [
            call(self.directory / "frame_000.png"),
            call(self.directory / "frame_001.png"),
            call(self.directory / "frame_002.png"),
        ])
        self.assertEqual(classify.call_args_list, [
            call(sentinel.ready), call(sentinel.release), call(sentinel.repeated_release),
        ])

    def test_fails_with_the_frame_path_when_the_reader_cannot_read_it(self):
        self.manifest.write_text("frame,timestamp_seconds\nmissing.png,40.0\n", encoding="utf-8")
        classify = Mock()
        with self.assertRaisesRegex(ValueError, "Could not read PNG frame: .*missing.png"):
            analyze_frames(self.manifest, Mock(return_value=None), classify)
        classify.assert_not_called()

    def test_rejects_invalid_manifests(self):
        cases = [
            ("filename,time\nframe.png,40\n", "must contain frame and timestamp_seconds"),
            ("frame,timestamp_seconds\nframe.png,invalid\n", "Invalid timestamp.*frames.csv:2"),
            ("frame,timestamp_seconds\nframe_000.png,41\nframe_001.png,40\n", "strictly increasing"),
        ]
        for contents, message in cases:
            with self.subTest(contents=contents):
                self.manifest.write_text(contents, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, message):
                    analyze_frames(self.manifest, Mock(return_value=sentinel.frame), Mock(return_value=SlingshotState.READY))

    @patch("analyze_launches.OpenCVBirdLocator")
    @patch("analyze_launches.read_image")
    def test_cli_wires_templates_and_outputs_the_launch_json(self, read, make_locator):
        self.manifest.write_text(
            "frame,timestamp_seconds\nframe_000.png,40.733333\nframe_001.png,40.8\n", encoding="utf-8"
        )
        fork = self.directory / "fork.png"
        red = self.directory / "red.png"
        read.side_effect = [sentinel.fork, sentinel.red, sentinel.ready, sentinel.released]
        make_locator.return_value = Mock(side_effect=[BirdPosition("red", 0, 0), BirdPosition("red", 1.5, 0)])
        stdout = StringIO()

        with redirect_stdout(stdout):
            main([str(self.manifest), "--fork-template", str(fork), "--bird-template", f"red={red}"])

        self.assertEqual(json.loads(stdout.getvalue()), {"launch_times_seconds": [40.8]})
        make_locator.assert_called_once_with(sentinel.fork, {"red": sentinel.red})
