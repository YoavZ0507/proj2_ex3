FROM python:3.12-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg tesseract-ocr tesseract-ocr-eng \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY analyze_shot.py extract_clip_frames.py ranking.py reporting.py scoring.py video_input.py video_score.py ./
COPY analyze_launches.py analyze_video.py launch_calibration.py launch_detection.py slingshot_classifier.py ./
COPY serve_ui.py analysis_runs.py ./
COPY data/launch-calibration.json data/recordings.json ./data/
COPY ui/ ./ui/

ENTRYPOINT ["python", "/app/analyze_shot.py"]
