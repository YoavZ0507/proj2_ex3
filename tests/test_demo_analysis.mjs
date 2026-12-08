import assert from 'node:assert/strict';
import test from 'node:test';
import { createDemoAnalyzer } from '../ui/demo-analysis.mjs';

test('reports progress and returns the ranked development example for a catalog selection', async t => {
  const wait = t.mock.fn(async () => {});
  const onProgress = t.mock.fn();
  const analyze = createDemoAnalyzer({ wait });

  const shots = await analyze({ recordingId: 'development' }, onProgress);

  assert.deepEqual(onProgress.mock.calls.map(call => call.arguments[0]), [
    { stage: 0, percent: 12 }, { stage: 1, percent: 45 },
    { stage: 2, percent: 78 }, { stage: 3, percent: 100 },
  ]);
  assert.equal(wait.mock.callCount(), 3);
  assert.deepEqual(shots.map(({ rank, shot_number }) => [rank, shot_number]), [[1, 1], [2, 3], [3, 5], [4, 6], [5, 4], [6, 2]]);
  assert.equal(shots.reduce((sum, shot) => sum + shot.points_added, 0), 59340);
});

test('rejects missing input and can retry the same browser file after a simulated failure', async t => {
  const progress = t.mock.fn();
  const analyze = createDemoAnalyzer({ wait: async () => {}, failFirstRun: true });
  const selection = { file: { name: 'test.mp4' } };

  await assert.rejects(analyze({}, progress), /יש לבחור סרטון/);
  assert.equal(progress.mock.callCount(), 0);
  await assert.rejects(analyze(selection, progress), /שלב זיהוי השיגורים/);
  assert.deepEqual(progress.mock.calls.map(call => call.arguments[0].percent), [12, 45]);
  const shots = await analyze(selection, progress);
  assert.equal(progress.mock.calls.at(-1).arguments[0].percent, 100);
  assert.equal(shots.length, 6);
});
