from contextlib import redirect_stdout
from email.message import Message
from io import BytesIO, StringIO
import json
from pathlib import Path
from subprocess import CalledProcessError, CompletedProcess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import call, patch
from urllib.error import HTTPError

from analyze_shot import main
from video_input import local_video
from video_score import extract_frame, read_score, recognize_score, score_sampled_shots


class VideoScoreTests(unittest.TestCase):
    @patch("video_score.subprocess.run")
    def test_extract_frame(self, run):
        run.return_value = CompletedProcess([], 0, stdout=b"frame")
        self.assertEqual(extract_frame(Path("recording.mp4"), 4.5), b"frame")
        command = run.call_args.args[0]
        self.assertEqual(command[0], "ffmpeg")
        self.assertEqual(command[command.index("-ss") + 1], "4.5")
        self.assertEqual(command[command.index("-i") + 1], "recording.mp4")

        run.return_value = CompletedProcess([], 0, stdout=b"")
        with self.assertRaisesRegex(ValueError, "No video frame at 4.5 seconds"):
            extract_frame(Path("recording.mp4"), 4.5)

    @patch("video_score.subprocess.run")
    def test_recognize_score(self, run):
        for output, score in [(b"0\n", 0), (b"13140\n", 13140)]:
            with self.subTest(output=output):
                run.return_value = CompletedProcess([], 0, stdout=output)
                self.assertEqual(recognize_score(b"crop", 12), score)
                self.assertEqual(run.call_args.args[0][0], "tesseract")
                self.assertEqual(run.call_args.kwargs["input"], b"crop")
        for output in [b"\n", b"13x40\n"]:
            with self.subTest(output=output):
                run.return_value = CompletedProcess([], 0, stdout=output)
                with self.assertRaisesRegex(ValueError, "Could not read a score at 12 seconds"):
                    recognize_score(b"crop", 12)

        run.side_effect = CalledProcessError(1, ["tesseract"], stderr=b"OCR process failed")
        with self.assertRaises(CalledProcessError):
            recognize_score(b"crop", 12)

    @patch("video_score.recognize_score", return_value=13140)
    @patch("video_score.prepare_score_image", return_value=b"processed crop")
    @patch("video_score.extract_frame", return_value=b"video frame")
    def test_read_score_connects_the_adapters_and_can_save_the_crop(self, extract, prepare, recognize):
        video = Path("recording.mp4")
        crop = [0.8, 0.0, 1.0, 0.2]
        with TemporaryDirectory() as directory:
            debug_dir = Path(directory) / "debug"
            self.assertEqual(read_score(video, 12.0, crop, debug_dir), 13140)
            self.assertEqual((debug_dir / "score_12.0.png").read_bytes(), b"processed crop")
        extract.assert_called_once_with(video, 12.0)
        prepare.assert_called_once_with(b"video frame", crop)
        recognize.assert_called_once_with(b"processed crop", 12.0)

    @patch("video_score.recognize_score")
    @patch("video_score.prepare_score_image", return_value=b"processed crop")
    def test_score_sampled_shots_reads_pngs_and_skips_unreadable_frames(self, prepare, recognize):
        crop = [0.8, 0.0, 1.0, 0.2]
        def recognise(image, seconds, *, psm):
            if psm == 8 and seconds < 4:
                raise ValueError("Unreadable score")
            return 100 if seconds < 4 else 102

        recognize.side_effect = recognise
        with TemporaryDirectory() as directory:
            frames = [(Path(directory) / f"{seconds}.png", seconds) for seconds in [3.7, 3.8, 3.9, 11.8, 11.9, 12.0]]
            for path, _ in frames:
                path.write_bytes(b"sampled frame")
            shot, = score_sampled_shots([4], frames, crop, bonus_start_seconds=12)

        self.assertEqual((shot.score_before, shot.score_after, shot.points_added), (100, 102, 2))
        self.assertEqual([(entry.args[1], entry.kwargs["psm"]) for entry in recognize.call_args_list], [
            (3.9, 8), (3.8, 8), (3.7, 8), (11.9, 8), (11.8, 8), (3.9, 7), (3.8, 7), (11.9, 7), (11.8, 7),
        ])
        prepare.assert_any_call(b"sampled frame", crop, grayscale=False)
        prepare.assert_any_call(b"sampled frame", crop, grayscale=True)


class VideoInputTests(unittest.TestCase):
    url = "https://example.test/recording.mp4"

    def test_local_path(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "recording.mp4"
            with self.assertRaisesRegex(ValueError, "Video file does not exist"):
                with local_video(str(path)):
                    self.fail("Expected an error for a missing file")
            path.touch()
            with local_video(str(path)) as supplied_path:
                self.assertEqual(supplied_path, path)
            self.assertTrue(path.is_file())

    @patch("video_input.urlopen")
    def test_direct_link_uses_a_temporary_file(self, open_url):
        open_url.return_value = self.response(b"video data", "video/mp4")
        with local_video(self.url) as path:
            self.assertEqual(path.read_bytes(), b"video data")
        self.assertFalse(path.exists())
        open_url.assert_called_once_with(self.url, timeout=30)

    @patch("video_input.urlopen")
    def test_http_errors_and_invalid_responses(self, open_url):
        for body, content_type, message in [
            (b"<html>watch page</html>", "text/html", "returned a web page"),
            (b"", "video/mp4", "returned an empty file"),
        ]:
            with self.subTest(content_type=content_type):
                open_url.return_value = self.response(body, content_type)
                with self.assertRaisesRegex(ValueError, message):
                    with local_video(self.url):
                        self.fail("Expected the response to be rejected")

        for error in [HTTPError(self.url, 404, "Not Found", {}, None), TimeoutError("Timed out")]:
            with self.subTest(error=error):
                open_url.side_effect = error
                with self.assertRaises(type(error)):
                    with local_video(self.url):
                        self.fail("Expected the connection error to propagate")

    @staticmethod
    def response(body, content_type):
        response = BytesIO(body)
        response.headers = Message()
        response.headers["Content-Type"] = content_type
        return response


class CliTests(unittest.TestCase):
    @patch("analyze_shot.read_score", side_effect=[0, 13140])
    def test_single_shot_outputs_json_with_a_mocked_reader(self, reader):
        crop = [0.8, 0.0, 1.0, 0.2]
        stdout = StringIO()
        with TemporaryDirectory() as directory, redirect_stdout(stdout):
            video = Path(directory) / "recording.mp4"
            video.touch()
            main([str(video), "--before", "4", "--after", "12", "--crop", *map(str, crop)])
        self.assertEqual(
            json.loads(stdout.getvalue()),
            {"score_before": 0, "score_after": 13140, "points_added": 13140},
        )
        self.assertEqual(reader.call_args_list, [call(video, 4.0, crop, None), call(video, 12.0, crop, None)])
