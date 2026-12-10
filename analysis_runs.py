"""Isolate local video analysis runs and make their progress available to the UI."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
from threading import Lock
from uuid import uuid4

from analyze_video import DEFAULT_PROFILE, analyze_video
from extract_clip_frames import extract_clip_frames


VIDEO_TYPES = {".mp4": "video/mp4", ".mov": "video/quicktime", ".webm": "video/webm"}


class AnalysisRuns:
    def __init__(self, catalog, video_dir, output_dir, reference_frames, *, analyzer=analyze_video):
        self.catalog = catalog
        self.video_dir = video_dir
        self.output_dir = output_dir
        self.reference_frames = reference_frames
        self.analyzer = analyzer
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.lock = Lock()
        self.jobs = {}

    def _recordings(self):
        return json.loads(self.catalog.read_text(encoding="utf-8"))

    def _catalog_path(self, recording):
        filename = recording.get("local_file")
        if not filename:
            raise ValueError("לקובץ הזה אין עותק מקומי.")
        path = (self.video_dir / filename).resolve()
        if not path.is_relative_to(self.video_dir) or not path.is_file():
            raise ValueError("קובץ הווידאו לא נמצא במאגר המקומי.")
        return path

    def start_catalog(self, recording_id):
        data = self._recordings()
        for recording in data["recordings"]:
            if recording["id"] == recording_id:
                source = self._catalog_path(recording)
                settings = data | recording
                return self._start(
                    source.suffix.lower(), lambda target: shutil.copyfile(source, target),
                    settings["score_crop"], settings.get("score_crop_in_game", False), recording.get("bonus_start_seconds"),
                )
        raise ValueError("הסרטון שנבחר אינו קיים במאגר.")

    def start_upload(self, filename, source, size):
        def save(target):
            with target.open("wb") as video:
                remaining = size
                while remaining:
                    chunk = source.read(min(remaining, 1024 * 1024))
                    if not chunk:
                        raise ValueError("העלאת הקובץ לא הושלמה. אפשר לנסות שוב.")
                    video.write(chunk)
                    remaining -= len(chunk)

        data = self._recordings()
        return self._start(Path(filename).suffix.lower(), save, data["score_crop"], data.get("score_crop_in_game", False), None)

    def _start(self, suffix, save, score_crop, score_crop_in_game, bonus_start):
        if suffix not in VIDEO_TYPES:
            raise ValueError("יש לבחור סרטון בפורמט MP4, MOV או WebM.")
        run_id = uuid4().hex
        folder = self.output_dir / run_id
        folder.mkdir(parents=True)
        video = folder / f"video{suffix}"
        try:
            save(video)
            self._update(run_id, status="queued", stage=-1)
            self.executor.submit(self._run, run_id, video, score_crop, score_crop_in_game, bonus_start)
        except Exception:
            with self.lock:
                self.jobs.pop(run_id, None)
            shutil.rmtree(folder, ignore_errors=True)
            raise
        return run_id

    def _references(self):
        if self.reference_frames.is_dir():
            return self.reference_frames
        data = self._recordings()
        development = next(recording for recording in data["recordings"] if recording["role"] == "development")
        profile = json.loads(DEFAULT_PROFILE.read_text(encoding="utf-8"))
        frame_names = [profile["fork"]["frame"], *(bird["frame"] for bird in profile["birds"])]
        last_frame = max(int(Path(name).stem.split("_")[-1]) for name in frame_names)
        extract_clip_frames(
            self._catalog_path(development), self.reference_frames, start=0,
            duration=(last_frame + 0.5) / profile["fps"], fps=profile["fps"],
        )
        return self.reference_frames

    def _run(self, run_id, video, score_crop, score_crop_in_game, bonus_start):
        try:
            self._update(run_id, status="running", stage=0)
            self.analyzer(
                video, video.parent / "report", reference_frames=self._references(), score_crop=score_crop,
                score_crop_in_game=score_crop_in_game, bonus_start_seconds=bonus_start,
                on_stage=lambda stage: self._update(run_id, stage=stage),
            )
            self._update(run_id, status="complete", stage=3, report=f"/runs/{run_id}/report/report.html",
                         csv=f"/runs/{run_id}/report/shots.csv", results=f"/runs/{run_id}/report/results.json")
        except Exception as error:
            self._update(run_id, status="failed", error=str(error) or type(error).__name__)

    def _update(self, run_id, **changes):
        with self.lock:
            self.jobs.setdefault(run_id, {}).update(changes)

    def status(self, run_id):
        with self.lock:
            details = self.jobs.get(run_id)
            return details.copy() if details is not None else None
