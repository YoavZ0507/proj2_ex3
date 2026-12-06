"""Run the video, OCR, and HTTP adapters with real dependencies."""

from contextlib import contextmanager
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from urllib.error import HTTPError

from video_input import local_video
from video_score import extract_frame, prepare_score_image, recognize_score


ROOT = Path(__file__).resolve().parents[1]
FIXTURE_CROP = (0.48, 0.04, 0.97, 0.30)


class QuietFileHandler(SimpleHTTPRequestHandler):
    def log_message(self, format, *args):
        pass


@contextmanager
def video_server(directory: Path):
    handler = partial(QuietFileHandler, directory=str(directory))
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            thread.join()


def run_analyzer(source, before, after, crop, debug_dir=None):
    command = [
        sys.executable, "-B", str(ROOT / "analyze_shot.py"), str(source),
        "--before", str(before), "--after", str(after), "--crop", *map(str, crop),
    ]
    if debug_dir:
        command.extend(["--debug-dir", str(debug_dir)])
    return subprocess.run(command, capture_output=True, text=True, timeout=120)


class ProviderIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        for executable in ("ffmpeg", "tesseract"):
            if shutil.which(executable) is None:
                raise RuntimeError(f"{executable} is required for the integration suite.")

        import cv2
        import numpy as np

        cls.cv2 = cv2
        cls.directory = Path(cls.enterClassContext(TemporaryDirectory()))
        for index, score in enumerate(("0", "13140", "15970")):
            frame = np.full((360, 640), 255, dtype=np.uint8)
            cv2.putText(frame, "99999", (45, 83), cv2.FONT_HERSHEY_SIMPLEX, 2, 0, 4)
            cv2.putText(frame, score, (360, 83), cv2.FONT_HERSHEY_SIMPLEX, 2, 0, 4)
            if not cv2.imwrite(str(cls.directory / f"frame_{index:02}.png"), frame):
                raise RuntimeError("Could not write the integration fixture frame.")

        cls.video = cls.directory / "score-samples.mkv"
        result = subprocess.run(
            [
                "ffmpeg", "-nostdin", "-v", "error", "-framerate", "1", "-i",
                str(cls.directory / "frame_%02d.png"), "-vf", "fps=10", "-c:v", "ffv1",
                "-pix_fmt", "gray", str(cls.video),
            ],
            capture_output=True, text=True, timeout=30,
        )
        if result.returncode:
            raise RuntimeError(f"Could not encode the integration fixture video: {result.stderr}")

    def test_ffmpeg_returns_the_frame_for_the_requested_time(self):
        import numpy as np

        encoded = extract_frame(self.video, 1.2)
        expected = (self.directory / "frame_01.png").read_bytes()
        actual_frame = self.cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), self.cv2.IMREAD_GRAYSCALE)
        expected_frame = self.cv2.imdecode(np.frombuffer(expected, dtype=np.uint8), self.cv2.IMREAD_GRAYSCALE)
        np.testing.assert_array_equal(actual_frame, expected_frame)

    def test_opencv_crop_and_tesseract_read_the_current_score(self):
        frame = (self.directory / "frame_01.png").read_bytes()
        crop = prepare_score_image(frame, list(FIXTURE_CROP))
        self.assertEqual(recognize_score(crop, 1.2), 13140)

    def test_http_video_runs_through_the_full_analyzer(self):
        debug_dir = self.directory / "debug"
        with video_server(self.directory) as url:
            for before, after, expected in [
                (0.2, 1.2, {"score_before": 0, "score_after": 13140, "points_added": 13140}),
                (1.2, 2.2, {"score_before": 13140, "score_after": 15970, "points_added": 2830}),
            ]:
                with self.subTest(before=before, after=after):
                    result = run_analyzer(f"{url}/{self.video.name}", before, after, FIXTURE_CROP, debug_dir)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(json.loads(result.stdout), expected)
            with self.assertRaises(HTTPError) as error:
                with local_video(f"{url}/missing.mkv"):
                    self.fail("Expected the HTTP server to reject the missing fixture")
            self.assertEqual(error.exception.code, 404)
        self.assertEqual(len(list(debug_dir.glob("score_*.png"))), 3)


class GameplayIntegrationTests(unittest.TestCase):
    def test_development_video_matches_both_manually_annotated_shots(self):
        source = os.environ.get("ANGRY_BIRDS_VIDEO")
        if not source:
            self.skipTest("Set ANGRY_BIRDS_VIDEO to the original development recording or its direct URL.")
        crop = os.environ.get("ANGRY_BIRDS_SCORE_CROP", "").split()
        self.assertEqual(len(crop), 4, "Set ANGRY_BIRDS_SCORE_CROP to four normalized box edges.")
        manifest = json.loads((ROOT / "data" / "recordings.json").read_text())
        reference = next(recording for recording in manifest["recordings"] if recording["role"] == "development")

        with local_video(source) as video:
            for (before, after), shot in zip(((4, 12), (12, 17)), reference["shots"][:2], strict=True):
                with self.subTest(shot=shot["number"]):
                    result = run_analyzer(video, before, after, crop, os.environ.get("ANGRY_BIRDS_DEBUG_DIR"))
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(json.loads(result.stdout), {
                        "score_before": shot["score_before"],
                        "score_after": shot["score_after"],
                        "points_added": shot["score_after"] - shot["score_before"],
                    })
