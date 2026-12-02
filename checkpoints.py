"""Forward checkpoints: plain NPZ arrays + JSON metadata, never pickle.

保存完整分布及采样历史，使用同目录临时文件和原子替换，避免半写入文件。
这与反向传播的 activation checkpoint 是两种独立功能。
"""
from dataclasses import asdict
import json
from pathlib import Path
import os
import tempfile

import numpy as np

from torch_solver import Case

VERSION = 1


def save_checkpoint(path, f, step, history, case, dtype, sample_steps, mass_initial):
    path = Path(path)
    metadata = dict(version=VERSION, case=asdict(case), dtype=dtype,
                    step=int(step), sample_steps=int(sample_steps),
                    mass_initial=float(mass_initial))
    fd, temporary = tempfile.mkstemp(prefix=path.name+'.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as handle:
            np.savez_compressed(handle, F=f, history=np.asarray(history, dtype=float),
                                metadata=json.dumps(metadata, allow_nan=False))
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def load_checkpoint(path):
    with np.load(path, allow_pickle=False) as data:
        metadata = json.loads(data['metadata'].item())
        f, history = data['F'].copy(), data['history'].copy()
    if metadata.get('version') != VERSION:
        raise ValueError('Unsupported checkpoint version')
    case = Case(**metadata['case'])
    step, sample = metadata['step'], metadata['sample_steps']
    for name, value, minimum in (('step', step, 0), ('sample_steps', sample, 1)):
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f'Invalid checkpoint {name}')
    if metadata['dtype'] not in ('float32', 'float64') or str(f.dtype) != metadata['dtype']:
        raise ValueError('Checkpoint dtype mismatch')
    nx, ny = (int(np.floor(length*case.N+.5))+1 for length in (case.Lx_D, case.Ly_D))
    if f.shape != (ny, nx, 9) or not np.isfinite(f).all() or np.any(f.sum(-1) <= 0):
        raise ValueError('Invalid checkpoint distribution')
    if history.ndim != 2 or history.shape[1] != 8 or not len(history) or not np.isfinite(history).all():
        raise ValueError('Invalid checkpoint history')
    if (history[0, 0] != 0 or np.any(np.diff(history[:, 0]) <= 0)
            or np.any(history[:, 0] > step) or np.any(history[:, 0] % 1)
            or not np.allclose(history[:, 1], history[:, 0]*case.U/case.N, rtol=0, atol=1e-12)):
        raise ValueError('Inconsistent checkpoint history steps/times')
    # 允许最后一条是非整采样间隔终点；续算时去掉它，保持原有采样节奏。
    if np.any(history[:-1, 0] % sample):
        raise ValueError('Checkpoint history is not on the sampling cadence')
    if not np.isfinite(metadata['mass_initial']) or metadata['mass_initial'] <= 0:
        raise ValueError('Invalid checkpoint initial mass')
    return case, f, history, metadata
