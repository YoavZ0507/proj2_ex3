import unittest

import numpy as np

from video_score import resolve_game_score_crop


class GameScoreCropTests(unittest.TestCase):
    def test_maps_the_same_game_crop_with_different_resolutions_and_padding(self):
        game_crop = [0.9, 0.05, 1.0, 0.1]
        for width, height, left, top, right, bottom in (
            (480, 360, 0, 0, 480, 360),
            (640, 360, 80, 0, 560, 360),
            (1920, 1080, 240, 0, 1680, 1080),
            (640, 480, 0, 60, 640, 420),
            (720, 1280, 22, 403, 688, 781),
        ):
            with self.subTest(size=(width, height)):
                frame = np.full((height, width), 12, dtype=np.uint8)
                frame[top:bottom, left:right] = 145
                mapped = resolve_game_score_crop([frame], game_crop)
                self.assertAlmostEqual(mapped[0] * width, left + 0.9 * (right - left))
                self.assertAlmostEqual(mapped[1] * height, top + 0.05 * (bottom - top))
                self.assertAlmostEqual(mapped[2] * width, right)
                self.assertAlmostEqual(mapped[3] * height, top + 0.1 * (bottom - top))

    def test_ignores_blank_frames_and_temporary_edges(self):
        typical = np.zeros((360, 640), dtype=np.uint8)
        typical[:, 80:560] = 140
        typical[5, 5] = 255
        blank = np.zeros_like(typical)
        flash = np.full_like(typical, 190)
        crop = [0.90625, 0.0555555556, 1.0, 0.1083333333]

        self.assertEqual(resolve_game_score_crop([blank, flash, typical, typical], crop), [
            0.8046875, crop[1], 0.875, crop[3],
        ])
        self.assertEqual(resolve_game_score_crop([blank], crop), crop)
