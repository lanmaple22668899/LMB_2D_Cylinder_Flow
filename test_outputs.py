"""GIF 解码、真实快照与独立频率信号检查。解析信号仅作测试，不作流动结果。"""
import hashlib
import json

import numpy as np
import pytest
from PIL import Image, ImageSequence

import config
from cylinder_torch import main as forward
from force_stats import force_statistics
from make_gif import main as redraw, save_gif


def test_forward_outputs_gif_and_statistics(tmp_path, monkeypatch):
    monkeypatch.setattr(config, 'SAVE_GIF', True)
    monkeypatch.setattr(config, 'SAVE_SNAPSHOTS', False)
    monkeypatch.setattr(config, 'GIF_FPS', 15)
    out = forward(['--device', 'cpu', '--N', '8', '--Lx-D', '8', '--Ly-D', '4',
                   '--t-end', str((8-.01)*.03/8), '--sample-dt', str(.03/8),
                   '--gif-dt', str(2*.03/8), '--output', str(tmp_path/'gif_run')])
    with np.load(out/'animation_frames.npz', allow_pickle=False) as a:
        np.testing.assert_array_equal(a['steps'], [0, 2, 4, 6, 8])
        assert a['fields'].shape[0] == 5
        assert np.isnan(a['fields'][:, :, a['solid']]).all()
    with Image.open(out/'flow.gif') as gif:
        assert gif.n_frames == 5 and gif.info['loop'] == 0
        decoded = [hashlib.sha256(frame.convert('RGB').tobytes()).hexdigest()
                   for frame in ImageSequence.Iterator(gif)]
        assert len(set(decoded)) == 5
        assert gif.info['duration'] == 70
    summary = json.loads((out/'run_summary.json').read_text())
    stats = json.loads((out/'force_statistics.json').read_text())
    assert summary['force_statistics'] == stats
    assert summary['gif']['frames'] == 5
    assert stats['St'] is None  # 8 步不可能提供可靠脱涡周期
    for name in ('coefficients.png', 'coefficients_window.png', 'force_statistics.png', 'force_statistics.csv', 'flow.png'):
        assert (out/name).exists()
    # 不重新求解即可重绘，修改播放帧率不修改实际模拟时刻。
    redraw([str(out), '--fps', '10'])
    with Image.open(out/'flow.gif') as gif:
        assert gif.n_frames == 5 and gif.info['duration'] == 100


def test_disabled_gif_does_not_collect_frames(tmp_path):
    out = forward(['--device', 'cpu', '--N', '8', '--Lx-D', '8', '--Ly-D', '4',
                   '--t-end', '.004', '--no-gif', '--no-snapshots', '--output', str(tmp_path/'no_gif')])
    assert not (out/'flow.gif').exists()
    assert not (out/'animation_frames.npz').exists()
    summary = json.loads((out/'run_summary.json').read_text())
    assert summary['gif'] is None and summary['snapshots'] == 0
    assert (out/'force_statistics.json').exists()


def test_frequency_and_fluctuation_rms_against_known_signal():
    t = np.arange(0, 200.0001, .05)
    h = np.ones((len(t), 8))
    h[:, 0], h[:, 1] = np.arange(len(t)), t
    h[:, 2] = 1.4+.1*np.cos(2*np.pi*.4*t)
    h[:, 3] = .05+.3*np.sin(2*np.pi*.2*t)
    h[0, 2:4] = 0
    stats = force_statistics(h, start=0)
    assert stats['St'] == pytest.approx(.2, abs=2e-4)
    assert stats['Cd_mean'] == pytest.approx(1.4)
    assert stats['Cd_rms'] == pytest.approx(.1/np.sqrt(2))
    assert stats['Cl_rms'] == pytest.approx(.3/np.sqrt(2))
    extra = h[-1].copy()
    extra[0] += 1
    extra[1] += .01
    extra[2:4] = 1000
    assert force_statistics(np.vstack([h, extra]), start=0)['Cd_mean'] == pytest.approx(1.4)
    for lift in (.02+0*t, .02+.01*t):
        h[:, 3] = lift
        assert force_statistics(h)['St'] is None


def test_invalid_gif_is_rejected_before_output(tmp_path):
    frame = np.ones((2, 4, 5))
    for frames, steps, fps in (([frame], [0], 0), ([frame], [0, 1], 15),
                               ([frame, frame], [2, 1], 15)):
        with pytest.raises(ValueError):
            save_gif(frames, steps, 8, 200., .03, fps, tmp_path)
    assert not (tmp_path/'flow.gif').exists()
