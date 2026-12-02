"""升阻力与斯托哈尔数统计入口；沿用受保护快照中已核验的统计方法。

独立重算：python force_stats.py <结果目录> --start <统计起始 t*>
"""
import argparse
from pathlib import Path

import numpy as np

from original.force_stats import force_statistics, save_force_statistics


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--start', type=float, help='start t*; default: saved statistics window')
    args = parser.parse_args(argv)
    start = args.start
    if start is None and (args.run_dir/'final_state.npz').exists():
        with np.load(args.run_dir/'final_state.npz', allow_pickle=False) as data:
            if 'stats_start' in data:
                start = float(data['stats_start'])
    history = np.loadtxt(args.run_dir/'history.csv', delimiter=',', skiprows=1, ndmin=2)
    return save_force_statistics(args.run_dir, history, start)


if __name__ == '__main__':
    main()
