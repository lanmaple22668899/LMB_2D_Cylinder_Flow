"""Restart, derivative validity and inverse artifact checks beyond source parity."""
import json

import numpy as np
import pytest
import torch

from checkpoints import load_checkpoint, save_checkpoint
from cylinder_torch import main as forward
from postprocess import vorticity, capture_frame
from run_experiment import main as experiment
from torch_solver import Case, CylinderTorch
from cuda_graph import CudaGraphForward


@pytest.mark.parametrize('values', [dict(N=9), dict(N=8.0), dict(Re=float('nan')),
    dict(U=float('inf')), dict(Lx_D=-1), dict(Ly_D=float('nan')),
    dict(perturbation=-1), dict(Re=1e30)])
def test_invalid_case(values):
    with pytest.raises(ValueError):
        Case(**values)


@pytest.mark.parametrize('argv', [ ['--t-end', 'nan'], ['--sample-dt', '-1'],
    ['--snapshot-dt', '0'], ['--checkpoint-dt', '-1'], ['--t-end', '150', '--stats-start', '200'] ])
def test_forward_bad_arguments(argv):
    with pytest.raises(SystemExit) as error:
        forward(argv)
    assert error.value.code == 2


@pytest.mark.parametrize('argv', [['inverse', '--samples', '0'],
    ['inverse', '--checkpoint', '-1'], ['inverse', '--initial-re', '1'],
    ['inverse', '--nu-factor', 'nan'], ['benchmark', '--steps', '0']])
def test_experiment_bad_arguments(argv):
    with pytest.raises(SystemExit) as error:
        experiment(argv)
    assert error.value.code == 2


def test_vorticity_masks_before_differencing():
    yy, xx = np.mgrid[:19, :23]
    solid = (xx-11)**2+(yy-9)**2 <= 9
    ux, uy = 3.*yy, 7.*xx
    # 固体值可任意；差分可靠区域必须完全不受这些值影响。
    ux[solid], uy[solid] = 12345., -4567.
    actual = vorticity(ux, uy, solid, 8, .03)
    invalid = solid.copy()
    invalid[1:] |= solid[:-1]
    invalid[:-1] |= solid[1:]
    invalid[:, 1:] |= solid[:, :-1]
    invalid[:, :-1] |= solid[:, 1:]
    np.testing.assert_array_equal(np.isnan(actual), invalid)
    np.testing.assert_allclose(actual[~invalid], 4*8/.03)
    m = CylinderTorch(Case(N=8, Lx_D=8, Ly_D=4))
    frame = capture_frame(m.initial_np, m.solid_np, 8, .03)
    assert np.isnan(frame[:, m.solid_np]).all()
    assert np.isnan(frame[1]).sum() > m.solid_np.sum()


@pytest.mark.parametrize('device', ['cpu']+(['cuda'] if torch.cuda.is_available() else []))
def test_forward_resume_matches_uninterrupted(device, tmp_path):
    # 13 是非整采样间隔终点，续算必须去掉这条临时采样。
    common = ['--device', device, '--no-gif', '--N', '8', '--Lx-D', '8', '--Ly-D', '4',
              '--sample-dt', str(5*.03/8), '--snapshots', '--snapshot-dt', str(7*.03/8),
              '--checkpoint-dt', str(11*.03/8)]
    part = forward(common+['--t-end', str((13-.01)*.03/8), '--output', str(tmp_path/'part')])
    case, f, history, meta = load_checkpoint(part/'checkpoint.npz')
    assert meta['step'] == 13 and history[-1, 0] == 13
    end = str((31-.01)*.03/8)
    restarted = forward(['--device', device, '--no-gif', '--resume', str(part/'checkpoint.npz'),
                         '--t-end', end, '--output', str(tmp_path/'resumed')])
    full = forward(common+['--t-end', end, '--output', str(tmp_path/'full')])
    with np.load(restarted/'final_state.npz') as a, np.load(full/'final_state.npz') as b:
        np.testing.assert_array_equal(a['F'], b['F'])
    h1 = np.loadtxt(restarted/'history.csv', delimiter=',', skiprows=1)
    h2 = np.loadtxt(full/'history.csv', delimiter=',', skiprows=1)
    np.testing.assert_array_equal(h1, h2)
    assert 13 not in h1[:, 0]
    with np.load(full/'fields.npz') as data:
        assert data['x_D'][-1] == 8 and data['y_D'][-1] == 4
        np.testing.assert_array_equal(data['vorticity_valid'], np.isfinite(data['vorticity_star']))
    r1 = json.loads((restarted/'run_summary.json').read_text())
    r2 = json.loads((full/'run_summary.json').read_text())
    assert r1['relative_mass_change'] == r2['relative_mass_change']
    with pytest.raises(SystemExit):
        forward(['--resume', str(part/'checkpoint.npz'), '--Re', str(case.Re * 2), '--output', str(tmp_path/'bad')])
    assert not (tmp_path/'bad').exists()


def test_corrupt_checkpoint(tmp_path):
    c = Case(N=8, Lx_D=8, Ly_D=4)
    m = CylinderTorch(c)
    h = [[0, 0, 0, 0, 1, 1, 1, .1]]
    f = m.initial_np.copy()
    f[2, 2, 0] = np.nan
    path = tmp_path/'invalid.npz'
    save_checkpoint(path, f, 0, h, c, 'float64', 5, 100.)
    with pytest.raises(ValueError, match='distribution'):
        load_checkpoint(path)


def test_advance_rejects_negative_counts():
    m = CylinderTorch(Case(N=8))
    with pytest.raises(ValueError):
        m.advance(m.initial, .53, -1)
    with pytest.raises(ValueError):
        m.advance(m.initial, .53, 5, checkpoint_every=-1)


def test_equilibrium_moments():
    # 独立验证 D2Q9 的零、一、二阶矩，不以原版实现作唯一真值。
    m = CylinderTorch(Case(N=8))
    rho = torch.tensor([.99, 1.02], dtype=torch.float64)
    ux = torch.tensor([.03, -.01], dtype=torch.float64)
    uy = torch.tensor([-.02, .04], dtype=torch.float64)
    f = m.equilibrium(rho, ux, uy)
    for actual, expected in zip(m.macro(f), (rho, ux, uy)):
        torch.testing.assert_close(actual, expected, rtol=1e-13, atol=1e-15)
    torch.testing.assert_close((f*m.cx**2).sum(-1), rho*(1/3+ux**2))
    torch.testing.assert_close((f*m.cy**2).sum(-1), rho*(1/3+uy**2))
    torch.testing.assert_close((f*m.cx*m.cy).sum(-1), rho*ux*uy)


def test_failed_inverse_preserves_auditable_results(tmp_path):
    out = tmp_path/'inverse'
    with pytest.raises(RuntimeError, match='Inverse validation failed'):
        experiment(['inverse', '--N', '8', '--warmup', '32', '--interval', '4',
                    '--samples', '2', '--maxiter', '1', '--output', str(out)])
    data = json.loads((out/'inverse.json').read_text())
    assert not data['validation_passed']
    assert not data['validation']['ad_optimizer']
    assert (out/'inverse_fields.npz').exists()
    with np.load(out/'observations.npz', allow_pickle=False) as a:
        loss = np.mean(((a['predicted_roi']-a['target_roi'])/a['U'])**2)*a['loss_scale']
        np.testing.assert_allclose(loss, data['final_loss'], rtol=1e-12, atol=1e-20)
        np.testing.assert_array_equal(a['steps'], [36, 40])


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable')
def test_graph_reset_from_evolved_state():
    m = CylinderTorch(Case(N=8), 'cuda')
    graph = CudaGraphForward(m, m.case.tau)
    with torch.no_grad():
        state = m.advance(m.initial, m.case.tau, 13)
        expected = m.advance(state, m.case.tau, 17)
        graph.reset(state)
        actual = graph.advance(17)
    torch.testing.assert_close(actual, expected, rtol=1e-11, atol=1e-13)
    with pytest.raises(ValueError):
        graph.reset(state.float())
    with pytest.raises(ValueError):
        graph.advance(-1)
