import { createDemoAnalyzer } from './demo-analysis.mjs';
import { createShotPlayback } from './shot-playback.mjs';

const form = document.getElementById('selection-form');
const dropZone = document.getElementById('drop-zone');
const input = document.getElementById('video-file');
const recordingId = document.getElementById('recording-id');
const recordings = Array.from(form.querySelectorAll('[data-recording]'));
const analyze = document.getElementById('analyze');
const status = document.getElementById('selection-status');
const error = document.getElementById('selection-error');
const workStage = document.getElementById('work-stage');
const stageRows = Array.from(document.querySelectorAll('.work-stages li'));
const workProgress = document.getElementById('work-progress');
const retryActions = document.getElementById('retry-actions');
const analysisError = document.getElementById('analysis-error');
const shotList = document.getElementById('shot-list');
const shotTemplate = document.getElementById('shot-row');
const video = document.getElementById('shot-video');
const playback = createShotPlayback(video);
const playbackError = document.getElementById('playback-error');
const displayPoints = new Intl.NumberFormat('he-IL');
const demoMode = new URLSearchParams(window.location.search).get('demo');
const demoAnalyzer = createDemoAnalyzer({ failFirstRun: demoMode === 'error' });
let pendingSelection;
let running = false;
let selectedShot;

function showScreen(name) {
  if (name !== 'results') playback.reset();
  for (const screen of ['selection', 'work', 'results']) {
    document.getElementById(`${screen}-screen`).hidden = screen !== name;
    const step = document.querySelector(`[data-step="${screen}"]`);
    if (screen === name) step.setAttribute('aria-current', 'step');
    else step.removeAttribute('aria-current');
  }
  document.getElementById(`${name}-heading`).focus();
}

function updateSelection(recording, filename = '') {
  recordingId.value = recording?.dataset.recording ?? '';
  recordings.forEach(button => button.setAttribute('aria-pressed', String(button === recording)));
  const name = recording?.querySelector('strong').textContent ?? filename;
  status.replaceChildren();
  if (name) {
    const selected = document.createElement('bdi');
    selected.textContent = name;
    status.append('נבחר: ', selected);
  } else {
    status.textContent = 'טרם נבחר סרטון';
  }
  analyze.disabled = !name;
  error.hidden = true;
}

function selectFile(files) {
  const count = files.length;
  const file = files[0];
  if (count !== 1 || file.size === 0 || !/\.(mp4|mov|webm)$/i.test(file.name)) {
    input.value = '';
    updateSelection(null);
    error.textContent = count > 1
      ? 'אפשר לבחור סרטון אחד בכל פעם.'
      : 'בחר קובץ וידאו שאינו ריק בפורמט MP4, MOV או WebM.';
    error.hidden = false;
    return;
  }
  if (files !== input.files) input.files = files;
  updateSelection(null, file.name);
}

function selectRecording(recording) {
  input.value = '';
  updateSelection(recording);
}

for (const recording of recordings.filter(button => !button.disabled)) {
  recording.classList.add('can-drag');
  recording.setAttribute('aria-describedby', 'library-help');
  const handle = document.createElement('span');
  handle.className = 'recording-grip';
  handle.setAttribute('aria-hidden', 'true');
  handle.textContent = '⠿';
  recording.append(handle);
  let drag;
  let suppressClick = false;

  recording.addEventListener('click', event => {
    if (!suppressClick || event.detail === 0) selectRecording(recording);
  });
  recording.addEventListener('pointerdown', event => {
    if (!event.isPrimary || event.button !== 0) return;
    suppressClick = false;
    if (event.pointerType === 'touch' && !handle.contains(event.target)) return;
    drag = { id: event.pointerId, x: event.clientX, y: event.clientY, moved: false };
    recording.setPointerCapture(event.pointerId);
  });
  const isOverDropZone = event => dropZone.contains(document.elementFromPoint(event.clientX, event.clientY));
  recording.addEventListener('pointermove', event => {
    if (drag?.id !== event.pointerId) return;
    if (Math.hypot(event.clientX - drag.x, event.clientY - drag.y) >= 8) drag.moved = true;
    if (!drag.moved) return;
    recording.classList.add('dragging-source');
    dropZone.classList.add('drop-ready');
    dropZone.classList.toggle('dragging', isOverDropZone(event));
  });
  function finishDrag(event) {
    if (drag?.id !== event.pointerId) return;
    suppressClick = drag.moved;
    if (drag.moved && event.type === 'pointerup' && isOverDropZone(event)) selectRecording(recording);
    drag = undefined;
    recording.classList.remove('dragging-source');
    dropZone.classList.remove('drop-ready', 'dragging');
  }
  recording.addEventListener('pointerup', finishDrag);
  recording.addEventListener('pointercancel', finishDrag);
  recording.addEventListener('lostpointercapture', finishDrag);
}

input.addEventListener('change', () => selectFile(input.files));

dropZone.addEventListener('dragover', event => {
  if (!event.dataTransfer.types.includes('Files')) return;
  event.preventDefault();
  event.dataTransfer.dropEffect = 'copy';
  dropZone.classList.add('dragging');
});
dropZone.addEventListener('dragleave', event => {
  if (!dropZone.contains(event.relatedTarget)) dropZone.classList.remove('dragging');
});
dropZone.addEventListener('drop', event => {
  event.preventDefault();
  dropZone.classList.remove('dragging');
  if (event.dataTransfer.files.length) selectFile(event.dataTransfer.files);
});

function updateProgress({ stage, percent }) {
  const label = stage < 0 ? 'מכינים את הסרטון' : stageRows[stage]?.firstElementChild.textContent ?? 'הדוח מוכן';
  if (workStage.textContent !== label) workStage.textContent = label;
  workProgress.value = percent;
  document.getElementById('work-percent').textContent = `${percent}%`;
  stageRows.forEach((row, index) => {
    row.dataset.state = index < stage ? 'done' : index === stage ? 'active' : 'pending';
    row.querySelector('.stage-status').textContent = index < stage ? 'הושלם' : index === stage ? 'בעיבוד' : 'ממתין';
  });
}

async function fetchJson(url, options) {
  const response = await fetch(url, options);
  const body = await response.json();
  if (!response.ok) throw new Error(body.error ?? 'השרת לא הצליח לעבד את הבקשה.');
  return body;
}

async function analyzeVideo(selection) {
  const upload = Boolean(selection.file);
  const { id } = await fetchJson(upload ? '/api/runs/upload' : '/api/runs', {
    method: 'POST',
    headers: upload
      ? { 'Content-Type': 'application/octet-stream', 'X-Video-Name': encodeURIComponent(selection.file.name) }
      : { 'Content-Type': 'application/json' },
    body: upload ? selection.file : JSON.stringify({ recordingId: selection.recordingId }),
  });
  while (true) {
    const job = await fetchJson(`/api/runs/${id}`);
    updateProgress({ stage: job.stage, percent: Math.round(100 * Math.max(0, job.stage) / 3) });
    if (job.status === 'failed') throw new Error(job.error);
    if (job.status === 'complete') return job;
    await new Promise(resolve => setTimeout(resolve, 450));
  }
}

function formatTime(seconds) {
  if (!Number.isFinite(seconds)) return '—';
  const centiseconds = Math.round(seconds * 100);
  const pad = number => String(number).padStart(2, '0');
  return [pad(Math.floor(centiseconds / 6000)), pad(Math.floor(centiseconds / 100) % 60)].join(':') +
    '.' + pad(centiseconds % 100);
}

function formatShotPoints(points) {
  return points === null ? 'לא ודאי' : `+${displayPoints.format(points)}`;
}

function renderResults({ shots, video: videoPath }, resultsUrl) {
  selectedShot = undefined;
  document.getElementById('shot-count').textContent = shots.length;
  const total = shots.reduce((sum, shot) => sum + (shot.points_added ?? 0), 0);
  document.getElementById('total-points').textContent = displayPoints.format(total);
  document.getElementById('no-shots').hidden = shots.length > 0;
  document.getElementById('shot-results').hidden = shots.length === 0;
  const canPlay = Boolean(videoPath && resultsUrl && shots.length);
  video.hidden = !canPlay;
  document.getElementById('watch-actions').hidden = !canPlay;
  if (canPlay) video.src = new URL(videoPath, resultsUrl).href;
  else if (video.hasAttribute('src')) {
    video.removeAttribute('src');
    video.load();
  }
  shotList.replaceChildren();

  function selectShot(shot, button) {
    playback.reset();
    playbackError.hidden = true;
    selectedShot = shot;
    for (const row of shotList.querySelectorAll('button')) row.setAttribute('aria-pressed', String(row === button));
    document.getElementById('shot-heading').textContent = `זריקה ${shot.shot_number}`;
    document.getElementById('shot-points').textContent = formatShotPoints(shot.points_added);
    document.getElementById('shot-start').textContent = formatTime(shot.pull_start_seconds);
    document.getElementById('shot-launch').textContent = formatTime(shot.launch_time_seconds);
    const angle = shot.angle_degrees;
    const direction = angle > 0 ? ' מטה' : angle < 0 ? ' מעלה' : '';
    document.getElementById('shot-angle').textContent = angle === null ? '—' : `${Math.abs(angle)}°${direction}`;
    const power = shot.power_percent;
    document.getElementById('shot-power').textContent = power === null ? '—' : `${power}%`;
    const meter = document.getElementById('shot-meter');
    meter.hidden = power === null;
    meter.value = power ?? 0;
    const preview = document.getElementById('shot-preview');
    preview.hidden = !shot.preview;
    if (shot.preview) preview.src = new URL(shot.preview, resultsUrl).href;
    else preview.removeAttribute('src');
    document.getElementById('preview-missing').hidden = Boolean(shot.preview) || !canPlay;
    document.getElementById('shot-score-warning').hidden = shot.points_added !== null;
  }

  shots.forEach(shot => {
    const row = shotTemplate.content.cloneNode(true);
    const button = row.querySelector('button');
    button.querySelector('[data-rank]').textContent = shot.rank ?? '—';
    button.querySelector('[data-shot]').textContent = `זריקה ${shot.shot_number}`;
    button.querySelector('[data-points]').textContent = formatShotPoints(shot.points_added);
    button.addEventListener('click', () => selectShot(shot, button));
    shotList.append(row);
  });
  if (shots.length) selectShot(shots[0], shotList.querySelector('button'));
}

document.getElementById('watch-shot').addEventListener('click', async () => {
  const shot = selectedShot;
  if (!shot) return;
  playbackError.hidden = true;
  try {
    await playback.play(shot.pull_start_seconds ?? shot.launch_time_seconds, shot.playback_end_seconds);
  } catch (error) {
    if (selectedShot === shot && error.name !== 'AbortError') playbackError.hidden = false;
  }
});

async function runAnalysis(selection) {
  if (running) return;
  running = true;
  retryActions.hidden = true;
  analysisError.hidden = true;
  document.getElementById('work-source').textContent = selection.name;
  document.getElementById('work-demo').hidden = !demoMode;
  updateProgress({ stage: -1, percent: 0 });
  showScreen('work');

  try {
    document.getElementById('report-links').hidden = Boolean(demoMode);
    if (demoMode) {
      renderResults({ shots: await demoAnalyzer(selection, updateProgress) });
      document.getElementById('results-heading').textContent = 'תוצאות ההדגמה';
      document.getElementById('results-source').textContent = 'נתוני דוגמה מסרטון הפיתוח';
    } else {
      const job = await analyzeVideo(selection);
      const resultsUrl = new URL(job.results, window.location.href);
      renderResults(await fetchJson(resultsUrl), resultsUrl);
      document.getElementById('open-report').href = job.report;
      document.getElementById('download-report').href = job.csv;
      document.getElementById('results-heading').textContent = 'תוצאות הניתוח';
      document.getElementById('results-source').textContent = selection.name;
    }
    showScreen('results');
  } catch (failure) {
    workStage.textContent = 'הניתוח נעצר';
    const active = stageRows.find(row => row.dataset.state === 'active');
    if (active) {
      active.dataset.state = 'failed';
      active.querySelector('.stage-status').textContent = 'נכשל';
    }
    analysisError.textContent = failure.message;
    analysisError.hidden = false;
    retryActions.hidden = false;
    document.getElementById('retry').focus();
  } finally {
    running = false;
  }
}

form.addEventListener('submit', async event => {
  event.preventDefault();
  if (analyze.disabled || running) return;
  const recording = recordings.find(button => button.dataset.recording === recordingId.value);
  const file = input.files[0];
  pendingSelection = {
    recordingId: recordingId.value,
    file,
    name: recording?.querySelector('strong').textContent ?? file?.name,
  };
  await runAnalysis(pendingSelection);
});

document.getElementById('retry').addEventListener('click', () => runAnalysis(pendingSelection));
document.getElementById('back-to-selection').addEventListener('click', () => showScreen('selection'));
document.getElementById('new-selection').addEventListener('click', () => showScreen('selection'));
