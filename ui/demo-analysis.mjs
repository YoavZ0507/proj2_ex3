const DEMO_SHOTS = [
  { shot: 1, points: 13140, pullStart: '00:03.80', angle: 15, power: 68 },
  { shot: 3, points: 12370, pullStart: '00:17.00', angle: 16, power: 60 },
  { shot: 5, points: 11910, pullStart: '00:32.93', angle: 27, power: 58 },
  { shot: 6, points: 11250, pullStart: '00:40.33', angle: 19, power: 63 },
  { shot: 4, points: 7840, pullStart: '00:25.00', angle: 28, power: 70 },
  { shot: 2, points: 2830, pullStart: '00:12.20', angle: 15, power: 39 },
];

export function createDemoAnalyzer({
  wait = milliseconds => new Promise(resolve => setTimeout(resolve, milliseconds)),
  failFirstRun = false,
} = {}) {
  let shouldFail = failFirstRun;
  return async (selection, onProgress) => {
    if (!selection || (!selection.recordingId && !selection.file)) {
      throw new Error('יש לבחור סרטון לפני הפעלת הניתוח.');
    }

    for (const [stage, percent] of [[0, 12], [1, 45], [2, 78]]) {
      onProgress({ stage, percent });
      await wait(550);
      if (stage === 1 && shouldFail) {
        shouldFail = false;
        throw new Error('עיבוד ההדגמה נעצר בשלב זיהוי השיגורים. אפשר לנסות שוב.');
      }
    }

    onProgress({ stage: 3, percent: 100 });
    return DEMO_SHOTS.map((shot, index) => ({ ...shot, rank: index + 1 }));
  };
}
