"""CPU-only tests for detection and output timing (no GPU, no media files). Run: python -m unittest discover tests"""
import unittest
from fractions import Fraction

import numpy as np

from happywan_vfi.detect import classify
from happywan_vfi.process import output_rate, target_times
from happywan_vfi.video import VideoInfo


def cadence_mad(n=97, phase=2, base=8.0, rep=0.03, seed=0):
    rng = np.random.default_rng(seed)
    mad = base + rng.uniform(-2, 2, n)
    mad[0] = np.nan
    for i in range(1, n):
        if i % 4 == phase:
            mad[i] = rep
    return mad


def info(frames=97, fps=24):
    return VideoInfo(path="x.mp4", width=64, height=36, fps=Fraction(fps), frames=frames, duration=frames / fps,
                     has_audio=False, constant_rate=True)


class DetectTest(unittest.TestCase):
    def test_cadence_found(self):
        d = classify(cadence_mad(), 24.0)
        self.assertEqual(d.phase, 2)
        self.assertEqual(d.repeats, [i for i in range(2, 96) if i % 4 == 2])
        self.assertAlmostEqual(d.effective_fps, 24 * (97 - 24) / 97, places=6)

    def test_off_phase_static_dip_ignored(self):
        mad = cadence_mad()
        mad[41] = 0.02  # an extra dip off the cadence
        d = classify(mad, 24.0)
        self.assertNotIn(41, d.repeats)
        self.assertIn(41, d.candidates)

    def test_static_scene_not_flagged(self):
        mad = np.full(50, 0.05)
        mad[0] = np.nan
        self.assertEqual(classify(mad, 24.0).repeats, [])

    def test_cut_neighbour_not_flagged(self):
        mad = cadence_mad()
        mad[31] = 80.0  # cut right after the repeat at 30
        self.assertNotIn(30, classify(mad, 24.0).repeats)

    def test_no_repeats(self):
        mad = cadence_mad(rep=8.0)
        d = classify(mad, 24.0)
        self.assertEqual(d.repeats, [])
        self.assertIsNone(d.phase)


class TimingTest(unittest.TestCase):
    def test_replace_keeps_slots(self):
        i = info()
        self.assertEqual(output_rate(i, "replace", 73, None), Fraction(24))
        self.assertEqual(target_times(i, "replace", Fraction(24)), [float(k) for k in range(97)])

    def test_drop_rate_keeps_duration(self):
        i = info(frames=96)
        r = output_rate(i, "drop", 72, None)
        self.assertEqual(r, Fraction(18))

    def test_retime_grid(self):
        i = info(frames=48)
        t = target_times(i, "retime", Fraction(48))
        self.assertEqual(len(t), 96)
        self.assertAlmostEqual(t[1], 0.5)


if __name__ == "__main__":
    unittest.main()
