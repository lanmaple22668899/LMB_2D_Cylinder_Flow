"""用已知频率/幅值的解析信号检查统计；这些信号不作为流动结果。"""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from force_stats import force_statistics


def periodic_history():
    t = np.arange(0, 200.0001, .05)
    data = np.ones((len(t), 8))
    data[:, 0] = np.arange(len(t))
    data[:, 1] = t
    data[:, 2] = 1.4+.1*np.cos(2*np.pi*.4*t)
    data[:, 3] = .05+.3*np.sin(2*np.pi*.2*t)
    data[0, 2:4] = 0  # 与求解器一致的初始占位值
    return data


class ForceStatisticsTests(unittest.TestCase):
    def test_known_mean_rms_and_frequency(self):
        result = force_statistics(periodic_history(), start=0)
        self.assertAlmostEqual(result['Cd_mean'], 1.4, places=12)
        self.assertAlmostEqual(result['Cl_mean'], .05, places=12)
        self.assertAlmostEqual(result['Cd_rms'], .1/np.sqrt(2), places=12)
        self.assertAlmostEqual(result['Cl_rms'], .3/np.sqrt(2), places=12)
        self.assertAlmostEqual(result['Cd_rms_total'], np.sqrt(1.4**2+.1**2/2), places=12)
        self.assertAlmostEqual(result['St'], .2, delta=2e-4)

    def test_explicit_window_excludes_startup(self):
        data = periodic_history()
        data[data[:, 1] < 100, 2:4] = 1000.
        result = force_statistics(data, start=100.05)
        self.assertAlmostEqual(result['Cd_mean'], 1.4, delta=1e-4)
        self.assertAlmostEqual(result['St'], .2, delta=2e-4)
        self.assertGreaterEqual(result['window_start'], 100.05)

    def test_short_terminal_interval_is_excluded(self):
        data = periodic_history()
        extra = data[-1].copy()
        extra[0] += 1
        extra[1] += .01
        extra[2:4] = 1000.
        result = force_statistics(np.vstack([data, extra]), start=0)
        self.assertAlmostEqual(result['Cd_mean'], 1.4, places=12)
        self.assertEqual(result['n_samples'], len(data)-1)
        self.assertEqual(result['window_end'], 200.)

    def test_steady_and_pure_trend_have_no_st(self):
        for slope in (0, .01):
            data = periodic_history()
            data[:, 3] = .02+slope*data[:, 1]
            result = force_statistics(data)
            self.assertIsNone(result['St'])
            self.assertIsNotNone(result['Cd_mean'])

    def test_short_and_empty_windows_have_no_st(self):
        data = periodic_history()
        self.assertIsNone(force_statistics(data[:8], 0)['St'])
        result = force_statistics(data, 300)
        self.assertIsNone(result['St'])
        self.assertIsNone(result['Cd_mean'])
        self.assertEqual(result['n_samples'], 0)

    def test_nonuniform_and_invalid_inputs(self):
        data = periodic_history()
        data[2500, 1] += .01
        self.assertIsNone(force_statistics(data)['St'])
        for start in (-1, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                force_statistics(periodic_history(), start)
        data[100, 1] = data[99, 1]
        with self.assertRaises(ValueError):
            force_statistics(data)


if __name__ == '__main__':
    unittest.main()
