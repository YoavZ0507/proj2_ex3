export function createShotPlayback(video) {
  let end = null;

  video.addEventListener('timeupdate', () => {
    if (end === null || video.seeking || video.currentTime < end) return;
    const boundary = end;
    end = null;
    video.pause();
    video.currentTime = boundary;
  });

  return {
    play(start, boundary) {
      end = Number.isFinite(boundary) && boundary > start ? boundary : null;
      video.currentTime = start;
      return video.play();
    },
    reset() {
      end = null;
      video.pause();
    },
  };
}
