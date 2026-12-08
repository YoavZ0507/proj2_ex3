import { createDemoAnalyzer } from './demo-analysis.mjs';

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
const displayPoints = new Intl.NumberFormat('he-IL');
const demoMode = new URLSearchParams(window.location.search).get('demo');
const demoAnalyzer = createDemoAnalyzer({ failFirstRun: demoMode === 'error' });
let pendingSelection;
let running = false;

function showScreen(name) {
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

recordings.forEach(recording => recording.addEventListener('click', () => {
  input.value = '';
  updateSelection(recording);
}));

input.addEventListener('change', () => selectFile(input.files));

dropZone.addEventListener('dragover', event => {
  event.preventDefault();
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

function renderResults(shots) {
  document.getElementById('shot-count').textContent = shots.length;
  document.getElementById('total-points').textContent = displayPoints.format(shots.reduce((sum, shot) => sum + shot.points, 0));
  shotList.replaceChildren();

  function selectShot(shot, button) {
    for (const row of shotList.querySelectorAll('button')) row.setAttribute('aria-pressed', String(row === button));
    document.getElementById('shot-heading').textContent = `זריקה ${shot.shot}`;
    document.getElementById('shot-start').textContent = shot.pullStart;
    const direction = shot.angle > 0 ? ' מטה' : shot.angle < 0 ? ' מעלה' : '';
    document.getElementById('shot-angle').textContent = `${Math.abs(shot.angle)}°${direction}`;
    document.getElementById('shot-power').textContent = `${shot.power}%`;
    document.getElementById('shot-meter').value = shot.power;
  }

  shots.forEach(shot => {
    const row = shotTemplate.content.cloneNode(true);
    const button = row.querySelector('button');
    button.querySelector('[data-rank]').textContent = shot.rank;
    button.querySelector('[data-shot]').textContent = `זריקה ${shot.shot}`;
    button.querySelector('[data-points]').textContent = `+${displayPoints.format(shot.points)}`;
    button.addEventListener('click', () => selectShot(shot, button));
    shotList.append(row);
  });
  selectShot(shots[0], shotList.querySelector('button'));
}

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
    document.getElementById('demo-results').hidden = !demoMode;
    if (demoMode) {
      renderResults(await demoAnalyzer(selection, updateProgress));
      document.getElementById('results-heading').textContent = 'תוצאות ההדגמה';
      document.getElementById('results-source').textContent = 'נתוני דוגמה מסרטון הפיתוח';
    } else {
      const job = await analyzeVideo(selection);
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
