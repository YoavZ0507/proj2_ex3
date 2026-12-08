import assert from 'node:assert/strict';
import test from 'node:test';
import { createShotPlayback } from '../ui/shot-playback.mjs';

test('starts the selected segment and pauses at its boundary after seeking completes', async t => {
  const video = new EventTarget();
  video.play = t.mock.fn(async () => {});
  video.pause = t.mock.fn();
  const player = createShotPlayback(video);

  await player.play(40.333, 45.933);
  assert.equal(video.currentTime, 40.333);
  assert.equal(video.play.mock.callCount(), 1);
  video.currentTime = 46.1;
  video.seeking = true;
  video.dispatchEvent(new Event('timeupdate'));
  assert.equal(video.pause.mock.callCount(), 0);
  video.seeking = false;
  video.dispatchEvent(new Event('timeupdate'));
  assert.equal(video.pause.mock.callCount(), 1);
  assert.equal(video.currentTime, 45.933);
});

test('clears the previous boundary when switching shots and permits playback with no end', async t => {
  const video = new EventTarget();
  video.play = async () => {};
  video.pause = t.mock.fn();
  const player = createShotPlayback(video);

  await player.play(4, 10);
  player.reset();
  video.currentTime = 11;
  video.dispatchEvent(new Event('timeupdate'));
  assert.equal(video.pause.mock.callCount(), 1);
  await player.play(12, null);
  video.currentTime = 20;
  video.dispatchEvent(new Event('timeupdate'));
  assert.equal(video.pause.mock.callCount(), 1);
});
