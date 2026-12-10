import json
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from analysis_runs import AnalysisRuns
from serve_ui import render_selection


class VideoSelectionTests(unittest.TestCase):
    def test_marks_only_existing_files_selectable_and_escapes_catalog_text(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            catalog = root / "recordings.json"
            catalog.write_text(json.dumps({
                "level": "Level <21>",
                "recordings": [
                    {"id": "training", "title": "Training & test", "local_file": "development.mp4"},
                    {"id": "validation", "local_file": "validation.mp4"},
                    {"id": "link-only", "source_url": "https://example.test/clip"},
                ],
            }), encoding="utf-8")
            (root / "development.mp4").touch()
            (root / "validation.mp4").mkdir()
            html = render_selection(catalog, root)

        self.assertIn('data-recording="training" aria-pressed="false">', html)
        self.assertIn('data-recording="validation" aria-pressed="false" disabled>', html)
        self.assertIn('data-recording="link-only" aria-pressed="false" disabled>', html)
        self.assertIn("Training &amp; test", html)
        self.assertIn("Level &lt;21&gt;", html)

    def test_renders_an_empty_catalog_with_local_file_selection_available(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            catalog = root / "recordings.json"
            catalog.write_text('{"level": "21", "recordings": []}', encoding="utf-8")
            html = render_selection(catalog, root)

        self.assertIn('class="recording-empty"', html)
        self.assertIn('type="file"', html)
        self.assertIn('id="analyze" disabled', html)


class AnalysisRunTests(unittest.TestCase):
    def test_catalog_and_upload_get_isolated_files_and_correct_settings(self):
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        catalog = root / "catalog.json"
        crop = [0.8, 0.05, 0.9, 0.1]
        catalog.write_text(json.dumps({
            "score_crop": crop,
            "score_crop_in_game": True,
            "recordings": [{"id": "development", "local_file": "dev.mp4", "bonus_start_seconds": 46}],
        }))
        (root / "dev.mp4").write_bytes(b"catalog video")
        refs = root / "reference"
        refs.mkdir()

        def analyze(video, output, **options):
            if video.read_bytes() == b"bad":
                raise ValueError("Unreadable video")
            options["on_stage"](2)
            output.mkdir()
            (output / "report.html").write_text("report")
            (output / "shots.csv").write_text("rank,shot\n")

        fake = Mock(side_effect=analyze)
        runs = AnalysisRuns(catalog, root, root / "runs", refs, analyzer=fake)
        try:
            first = runs.start_catalog("development")
            second = runs.start_upload("../../my-video.MOV", BytesIO(b"user video"), 10)
            failed = runs.start_upload("unreadable.mp4", BytesIO(b"bad"), 3)
            with self.assertRaisesRegex(ValueError, "לא הושלמה"):
                runs.start_upload("truncated.mp4", BytesIO(b"partial"), 10)
        finally:
            runs.executor.shutdown()

        self.assertEqual({path.name for path in runs.output_dir.iterdir()}, {first, second, failed})
        self.assertEqual((runs.output_dir / first / "video.mp4").read_bytes(), b"catalog video")
        self.assertEqual((runs.output_dir / second / "video.mov").read_bytes(), b"user video")
        self.assertEqual([call.kwargs["bonus_start_seconds"] for call in fake.call_args_list], [46, None, None])
        self.assertEqual(fake.call_args_list[0].kwargs["score_crop"], crop)
        self.assertTrue(all(call.kwargs["score_crop_in_game"] for call in fake.call_args_list))
        self.assertEqual(fake.call_args_list[0].kwargs["reference_frames"], refs)
        self.assertEqual(runs.status(first)["report"], f"/runs/{first}/report/report.html")
        self.assertEqual(runs.status(second)["status"], "complete")
        self.assertEqual(runs.status(failed)["error"], "Unreadable video")
        self.assertEqual(runs.status(failed)["status"], "failed")
