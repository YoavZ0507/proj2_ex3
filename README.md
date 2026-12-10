# Angry Birds Shot Analyzer

The full report command connects launch detection, score verification, ranking, and report generation. The latest Docker run matched all six development launches and point gains. On the validation recording, it matched four of five launches with no extra detections and verified the gains for shots 2 and 3.

## Project goal

Given a gameplay recording of one Angry Birds level attempt, the analyzer finds each launch and ranks the shots by the points they added. The main question is **which shot contributed the most to the score, and when did it happen?** All game data comes from the recording.

## What the user gets

The analyzer takes a local video file and produces an HTML report with a video player and a ranked table. Each shot has one playback button. It starts at the detected pull, or at the launch if the pull start is unavailable. The launch time stays visible in the table. A CSV export contains the scores and rankings for comparing runs.

When the last stretched position is visible, the report shows the pull angle, the distance in fork widths, and a relative pull-power meter. A pull straight to the left is 0°. The default profile uses 2.56 fork widths as 100%, based on the outer limit of its stretch-search region. The meter estimates how far the bird was pulled relative to that reference. Profiles without a pull reference still show the angle and distance.

| Rank | Shot | Launch time | Points added | Share of attributed points |
| --- | --- | --- | --- | --- |
| 1 | 2 | 00:24 | 18,000 | 50% |
| 2 | 1 | 00:08 | 12,000 | 33% |
| 3 | 3 | 00:41 | 6,000 | 17% |

Points added are the difference between the score just before a launch and the score after the action settles. The share divides those points by the total points confidently attributed to shots in that attempt. End-of-level bonuses are excluded. If score changes overlap or the bonus cannot be separated, the affected shot still appears with its timestamp and an uncertain status. Its score and rank are left blank. If the total confidently attributed score is zero, percentage shares are left blank.

The `write_report()` function in [reporting.py](reporting.py) takes ranked results, a local video path, and a new output directory. It writes `report.html` and `shots.csv` together. The HTML locates the video relative to the output directory, so keep the same directory layout when moving the files or mounting them into Docker.

## Open the video selection screen

From the project directory, run `python3 -B serve_ui.py` and open `http://127.0.0.1:8000`. Drag an available recording from the local catalog onto the drop zone or click it to select it. You can also drop a video file from your computer or use the file picker. The catalog uses the filenames in `data/recordings.json`. Use `--video-dir` if the recordings live in another folder.

The analysis button starts the real analyzer and shows its current stage. Select a ranked shot to see its pull angle, power, and annotated frame. The playback button starts at the pull or launch and pauses at the last confirmed score reading or the next shot boundary when one is available. The standalone HTML report, CSV, and the JSON used by the interface are saved under the selected output directory (`output/runs` by default).

Uploaded recordings get the default scoreboard crop relative to the visible game area. The analyzer samples several frames to exclude dark side or top and bottom bars before mapping the crop to the full frame. Supply a catalog entry when a recording needs a different crop or a known bonus cutoff. By default the server prepares and reuses calibration frames from the development recording. Use `--reference-frames` to point at an existing reference directory.

Run the real analyzer in its Docker environment if FFmpeg, OpenCV, and Tesseract are unavailable locally:

```sh
docker build -t angry-birds-analyzer .
docker run --rm -p 127.0.0.1:8000:8000 -v "$(pwd):/workspace" \
  --entrypoint python angry-birds-analyzer /app/serve_ui.py \
  --host 0.0.0.0 --video-dir /workspace --output-dir /workspace/output/runs
```

Add `?demo=1` to the local URL to use the example results and `?demo=error` to simulate a failure on the first attempt and test the retry flow.

Run `node --test tests/*.mjs` to check the demonstration logic and shot playback with mocks.

## Run the full report command

Use the development reference frames extracted in [the calibration instructions](#run-the-calibrated-launch-checks). Mount the video, reference frames, and report destination under one shared directory so the HTML can locate the video after the container exits.

```sh
docker build -t angry-birds-analyzer .
docker run --rm --network none -v "$(pwd):/workspace" \
  --entrypoint python angry-birds-analyzer /app/analyze_video.py \
  /workspace/videoplayback.mp4 /workspace/output/shot-report \
  --reference-frames /workspace/output/development \
  --game-score-crop 0.90625 0.0555555556 1 0.1083333333 \
  --bonus-start 46
```

The report command reads the video duration, extracts frames at the calibration profile's frame rate, and produces the reports in the new destination. Intermediate frames are temporary. Use `--game-score-crop` for coordinates inside the visible game area or `--score-crop` for a fixed crop in the full frame. The development run uses `46` seconds as a manually checked cutoff before the bonus. Use a cutoff that matches the recording you are analyzing. When the flag is omitted, the last shot appears as uncertain.

The development recording matched all six manually annotated launch windows and attributed 59,340 points to the six shots. The validation recording used both OCR methods and verified 2,410 points for shot 2 and 19,610 for shot 3. Shot 1 had no confirmed starting score, shot 4 had an ambiguous ending score, and shot 5 was missed.

## Technical workflow

1. **FFmpeg** extracts video frames with timestamps.
2. **OpenCV** examines the slingshot area for launches and crops the on-screen score for text recognition.
3. **Tesseract** first reads a thresholded score crop. **Python** checks readings across neighboring frames and uses the primary readings when every sampled boundary is confirmed and the scores never decrease. Otherwise it adds candidates from an enlarged grayscale crop and confirms values shared by the longest nondecreasing sequences.
4. **Python** calculates points and percentage shares, ranks the shots, and writes the HTML and CSV reports.
5. **Docker** packages the entire analyzer and its dependencies in one container. The container reads the video from a mounted input directory and writes the reports to a mounted output directory.

## Milestones

| Milestone | Work | Completion check |
| --- | --- | --- |
| **1. Select and annotate two recordings** | Choose two separately recorded attempts with multiple shots, a visible slingshot, and a readable score. Prefer the same level and game version. Confirm permission to use and show the clips. Record each launch time, the score before and after each shot, and the start of any end-of-level bonus. | Both recordings have a manual reference table for validation. |
| **2. Measure the impact of one shot** | Extract frames around a manually marked launch, crop the scoreboard, and read the score before and after the shot settles. | The tool reproduces the manually calculated point gain for one shot in the first recording. |
| **3. Detect launches automatically** | Use the visual sequence around the slingshot to distinguish a release from pulling back or canceling a shot. Emit one timestamp per detected launch. | The first recording produces a launch list that can be compared with the manual timestamps. |
| **4. Build the ranking and reports** | Combine launch timestamps with score readings. Rank shots with attributable points, flag uncertain shots, and generate the HTML report and CSV. | One video produces a ranked report, and each shot's playback button starts at its pull or launch. |
| **5. Validate both recordings in Docker** | Build the image and run the same analyzer and settings on both recordings. Compare the detected launches, point gains, and ranking with the manual references. | Both recordings run through the same container. The evaluation reports missed or extra launches, point discrepancies, and whether the resulting order matches the manual ranking. |

Use the first recording to tune the layout and detection settings. Keep the second recording for independent validation with those settings.

## Run the single-shot prototype

Place a local video file in a folder such as `videos/`. Pick one timestamp just before the launch and another after the score settles, before any end-of-level bonus. Identify the box containing the current score digits and exclude the neighboring high score and labels.

```sh
docker build -t angry-birds-analyzer .
docker run --rm --network none -v "$(pwd)/videos:/videos:ro" \
  angry-birds-analyzer /videos/development.mp4 \
  --before 4 --after 12 --crop 0.8046875 0.0555555556 0.875 0.1083333333
```

`--crop` takes the left, top, right, and bottom edges of the box, as fractions of the full video frame, including any letterboxing. The coordinates above were measured on the 640 × 360 development recording. Adjust them if your file has different framing. The times refer to the start of that file, so adjust them if the video was trimmed.

The tool prints JSON with `score_before`, `score_after`, and `points_added`. The first shot in the development recording is the initial acceptance case. Its annotated scores are `0` and `13140`, so the expected gain is `13140` points.

Add `--debug-dir /output` and mount a writable directory at `/output` to save the two processed score crops. For a direct HTTP(S) video file, pass its URL as the video argument and run with network access. The YouTube links in the recording manifest point to watch pages. The prototype accepts a local copy of the recording or a direct video-file link.

### Unit tests and mocks

```sh
python3 -B -m unittest discover -s tests -v
```

The suite uses the Python standard library. It tests score calculation with real values and the single-shot workflow with a mocked reader. It also tests the FFmpeg and Tesseract adapters with mocked subprocess output and video intake with mocked HTTP responses. A CLI test checks the resulting JSON without running external tools.

### Integration tests

The integration suite generates a short video with known scores. It checks FFmpeg frame extraction, OpenCV cropping and Tesseract recognition, and the full CLI against a local HTTP server. The HTTP test also checks that the download adapter reports a missing file. These tests use real tools and a loopback connection.

```sh
docker build -t angry-birds-analyzer .
docker run --rm --network none -v "$(pwd)/integration:/app/integration:ro" \
  --entrypoint python angry-birds-analyzer -B -m unittest discover -s integration -v
```

The gameplay check requires the original [development recording](https://www.youtube.com/watch?v=WavzsK_v3wc) as a file you can use or a direct HTTP(S) video URL. Set `ANGRY_BIRDS_SCORE_CROP` to the four crop edges measured on that file. The test uses the original video timeline and checks both scoreboard readings and the gain for each of the first two shots.

| Shot | Sample times | Expected scores | Expected gain |
| --- | --- | --- | --- |
| 1 | 4 s and 12 s | 0 and 13,140 | 13,140 |
| 2 | 12 s and 17 s | 13,140 and 15,970 | 2,830 |

```sh
# Set this to the measured crop before running, using four space-separated fractions.
: "${ANGRY_BIRDS_SCORE_CROP:?Set the measured score crop}"
mkdir -p output
docker run --rm --network none \
  -v "$(pwd)/integration:/app/integration:ro" \
  -v "$(pwd)/data:/app/data:ro" \
  -v "$(pwd)/videos:/videos:ro" \
  -v "$(pwd)/output:/output" \
  -e ANGRY_BIRDS_VIDEO=/videos/development.mp4 \
  -e ANGRY_BIRDS_SCORE_CROP="$ANGRY_BIRDS_SCORE_CROP" \
  -e ANGRY_BIRDS_DEBUG_DIR=/output \
  --entrypoint python angry-birds-analyzer -B -m unittest discover -s integration -v
```

For a direct URL, set `ANGRY_BIRDS_VIDEO` to that URL and enable network access for the container. The gameplay check is skipped if the recording is unspecified. A supplied recording with a missing crop, an unreadable score, or a score mismatch causes the check to fail.

## Reference recordings

The [recording manifest](data/recordings.json) preserves the source links and the manual shot annotations for both Poached Eggs 1–21 attempts. It records launch windows, scores before and after each shot, and the end-of-level bonus separately. The launch windows are approximate and use each YouTube video's original timeline. If a clip is trimmed for analysis, subtract its start offset before comparing timestamps.

- Development recording from [AngryBirdsNest](https://www.youtube.com/watch?v=WavzsK_v3wc)
- Validation recording from the [official Angry Birds channel](https://www.youtube.com/watch?v=kLJSmVu3Xj8)

The manifest stores links. Permission to reuse and show the clips for submission still needs to be confirmed.

## Extract a calibration clip for launch detection

Use the frame extraction command to inspect a short segment before implementing visual launch detection. The example samples the development recording from `40` seconds up to, but excluding, `42` seconds at `15` frames per second.

```sh
docker build -t angry-birds-analyzer .
mkdir -p output
docker run --rm --network none \
  -v "$(pwd)/videoplayback.mp4:/input/development.mp4:ro" \
  -v "$(pwd)/output:/output" \
  --entrypoint python angry-birds-analyzer /app/extract_clip_frames.py \
  /input/development.mp4 /output/launch-calibration --start 40 --duration 2 --fps 15
```

The command writes `frame_000.png` through `frame_029.png` and a `frames.csv` index with sample times on the original video timeline. Choose a new destination when rerunning the command. A missing frame or an FFmpeg error leaves the destination unpublished.

## Analyze the extracted frames

The launch command reads frames in CSV order and sends them through one classifier instance. Use reference PNGs cropped around the fork and each bird kind at the same scale as the sampled frames. The following example assumes the calibration output is in `output/launch-calibration/` and the reference PNGs are in `output/templates/`.

```sh
docker run --rm --network none -v "$(pwd)/output:/output:ro" \
  --entrypoint python angry-birds-analyzer /app/analyze_launches.py \
  /output/launch-calibration/frames.csv --fork-template /output/templates/fork.png \
  --bird-template red=/output/templates/red.png --bird-template yellow=/output/templates/yellow.png
```

The command prints JSON such as `{"launch_times_seconds": [40.8]}`. The template flags are useful for experiments with individual reference images.

### Run the calibrated launch checks

The [calibration profile](data/launch-calibration.json) specifies reference crops from the development recording for the fork and for blue, red, and yellow birds. If the original fork template has no match, the locator also tries resized templates. A scaled match must stay consistent for three consecutive frames. The locator then scales the bird templates and search area to the fork. It can bridge a short gap in visibility when the same bird is subsequently seen moving forward.

First extract the development recording from time zero at 15 fps so the profile can load its numbered reference frames. Reuse the two-second clip extracted above for the calibration check.

```sh
docker run --rm --network none \
  -v "$(pwd)/videoplayback.mp4:/input/development.mp4:ro" \
  -v "$(pwd)/output:/output" \
  --entrypoint python angry-birds-analyzer /app/extract_clip_frames.py \
  /input/development.mp4 /output/development --start 0 --duration 64 --fps 15

docker run --rm --network none -v "$(pwd)/output:/output:ro" \
  --entrypoint python angry-birds-analyzer /app/analyze_launches.py \
  /output/development/frames.csv --profile /app/data/launch-calibration.json \
  --reference-frames /output/development
```

The development run produced six launch times within the manually annotated windows, with no extra detections.

| Shot | Time in seconds |
| --- | ---: |
| 1 | 4.666667 |
| 2 | 13.000000 |
| 3 | 17.800000 |
| 4 | 25.666667 |
| 5 | 34.000000 |
| 6 | 41.266667 |

Run the automated launch checks with the same extracted frames.

```sh
docker run --rm --network none \
  -v "$(pwd)/output:/output:ro" \
  -v "$(pwd)/integration:/app/integration:ro" \
  -v "$(pwd)/data/recordings.json:/app/data/recordings.json:ro" \
  -e ANGRY_BIRDS_LAUNCH_DEV_FRAMES=/output/development \
  -e ANGRY_BIRDS_LAUNCH_CLIP_FRAMES=/output/launch-calibration \
  --entrypoint python angry-birds-analyzer -B -m unittest discover -s integration -p test_launch_recordings.py -v
```

To validate the second recording, extract it separately at 15 fps using its original timeline, then pass `ANGRY_BIRDS_LAUNCH_VALIDATION_FRAMES` with the location of that output inside the container. Keep the development reference frames and profile unchanged for the validation run. The check reports missed shot numbers and extra detection times.
