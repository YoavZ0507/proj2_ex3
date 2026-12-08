const DEMO_SHOTS = [
  { shot_number: 1, points_added: 13140, pull_start_seconds: 3.8, launch_time_seconds: 4.67, angle_degrees: 15, power_percent: 68 },
  { shot_number: 3, points_added: 12370, pull_start_seconds: 17, launch_time_seconds: 17.8, angle_degrees: 16, power_percent: 60 },
  { shot_number: 5, points_added: 11910, pull_start_seconds: 32.93, launch_time_seconds: 34, angle_degrees: 27, power_percent: 58 },
  { shot_number: 6, points_added: 11250, pull_start_seconds: 40.33, launch_time_seconds: 41.27, angle_degrees: 19, power_percent: 63 },
  { shot_number: 4, points_added: 7840, pull_start_seconds: 25, launch_time_seconds: 25.67, angle_degrees: 28, power_percent: 70 },
  { shot_number: 2, points_added: 2830, pull_start_seconds: 12.2, launch_time_seconds: 13, angle_degrees: 15, power_percent: 39 },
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
