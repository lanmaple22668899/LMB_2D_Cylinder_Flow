"""Serial Re=300..800 sweep of the existing N32 CUDA case; retain all outputs/failures."""
from pathlib import Path
from datetime import datetime
import csv
import hashlib
import json
import os
import re
import runpy
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parent
RE_VALUES = list(range(300, 801, 100))
STAMP = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
BATCH = ROOT/'results'/f'{STAMP}_Re300_800_N32_sweep'
CONFIG = ROOT/'config.py'
RE_LINE = re.compile(rb'(?m)^(Re\s*=\s*)([0-9]+(?:\.[0-9]*)?)([^\r\n]*)$')
REQUIRED = ['flow.gif', 'flow.png', 'force_statistics.png', 'force_statistics.csv',
            'force_statistics.json', 'coefficients.png', 'coefficients_window.png',
            'history.csv', 'final_state.npz', 'checkpoint.npz', 'run_summary.json']


def atomic_json(path, data):
    tmp = path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(path)


def status():
    atomic_json(BATCH/'batch_status.json', manifest)


def set_reynolds(value, previous_bytes):
    # Guard against overwriting a concurrent manual edit; change only Re's numeric value.
    actual = CONFIG.read_bytes()
    if actual != previous_bytes:
        raise RuntimeError('Config changed externally; stopping rather than overwriting user edits.')
    matches = list(RE_LINE.finditer(actual))
    if len(matches) != 1:
        raise RuntimeError('Expected exactly one literal Re assignment in config.py')
    new = RE_LINE.sub(lambda m: m[1]+f'{value}.0'.encode()+m[3], actual)
    if new != actual:
        tmp = CONFIG.with_name('config.reynolds_sweep.tmp')
        with tmp.open('xb') as f:
            f.write(new)
        tmp.replace(CONFIG)
    return new


def execute(output, log, smoke):
    command = [sys.executable, '-u', '-B', str(ROOT/'cylinder_torch.py'),
               '--device', 'cuda', '--output', str(output)]
    if smoke:
        command += ['--t-end', '0.1', '--no-gif', '--no-snapshots']
    log.write(('COMMAND '+subprocess.list2cmdline(command)+'\n').encode())
    log.flush()
    result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                            env=dict(os.environ, MPLBACKEND='Agg', PYTHONUNBUFFERED='1'))
    if result.returncode:
        raise RuntimeError(f'CUDA solver failed: exit={result.returncode}, output={output}')


def verify_case(output, config_bytes, re_value):
    import numpy as np
    from PIL import Image, ImageDraw
    summary = json.loads((output/'run_summary.json').read_text(encoding='utf-8'))
    stats = json.loads((output/'force_statistics.json').read_text(encoding='utf-8'))
    diag = json.loads((output/'diagnostics.json').read_text(encoding='utf-8'))
    case = summary['case']
    assert case['N'] == 32 and case['Re'] == re_value
    assert case['U'] == initial['U'] and case['Lx_D'] == initial['Lx_D'] and case['Ly_D'] == initial['Ly_D']
    assert summary['backend'] == 'cuda_graph' and summary['dtype'] == 'float64'
    assert summary['start_step'] == 0 and summary['t_end_actual'] >= initial['t_end']
    assert summary['diagnostics']['finite'] and all(x['finite'] for x in diag['samples'])
    with np.load(output/'final_state.npz', allow_pickle=False) as checkpoint:
        assert np.isfinite(checkpoint['F']).all()
    h = np.loadtxt(output/'history.csv', delimiter=',', skiprows=1)
    assert np.isfinite(h).all()
    assert int(h[-1, 0]) == summary['steps']
    assert abs(h[-1, 1]-summary['t_end_actual']) < 1e-8
    window = h[(h[:, 1] >= stats['window_start']-1e-9) & (h[:, 1] <= stats['window_end']+1e-9)]
    assert len(window) == stats['n_samples']
    for name, measured in [('Cd_mean', window[:, 2].mean()), ('Cd_rms', window[:, 2].std()),
                           ('Cl_mean', window[:, 3].mean()), ('Cl_rms', window[:, 3].std())]:
        assert np.isclose(measured, stats[name], rtol=1e-10, atol=1e-12)
    with Image.open(output/'flow.gif') as gif:
        frames = gif.n_frames
        assert frames == summary['gif']['frames'] == summary['snapshots']
        sheet = Image.new('RGB', (1203, 453), 'white')
        draw = ImageDraw.Draw(sheet)
        choices = [0, frames//2, frames-1]
        duration = 0
        for i in range(frames):
            gif.seek(i)
            gif.load()
            duration += gif.info.get('duration', 0)
            if i in choices:
                col = choices.index(i)
                im = gif.convert('RGB')
                im.thumbnail((401, 433))
                sheet.paste(im, (col*401, 20))
                draw.text((col*401+5, 3), f'Re={re_value}, GIF frame {i}/{frames-1}', fill='black')
        sheet.save(output/'delivery_contact_sheet.png')
    assert all((output/name).is_file() for name in REQUIRED)
    assert CONFIG.read_bytes() == config_bytes, 'Config changed during solve'
    (output/'config_used.py').write_bytes(config_bytes)
    check = dict(config_sha256=hashlib.sha256(config_bytes).hexdigest(),
                 config_unchanged_during_run=True, all_diagnostic_samples_finite=True,
                 final_distribution_finite=True, history_finite=True, history_rows=len(h),
                 statistics_recomputed=True, statistics_samples=len(window),
                 all_gif_frames_decoded=True, gif_frames=frames, gif_duration_ms=duration,
                 files={name:(output/name).stat().st_size for name in REQUIRED})
    atomic_json(output/'delivery_verification.json', check)
    return summary, stats, check


def summary_files():
    fields = ['Re', 'N', 'state', 'Cd_mean', 'Cd_rms', 'Cl_mean', 'Cl_rms', 'St',
              'St_from_periods', 't_end_actual', 'rho_mean_final', 'max_mach_final', 'output', 'error']
    rows = []
    for item in manifest['cases']:
        summary = item.get('summary', {})
        stat = item.get('statistics', {})
        rows.append(dict(Re=item['Re'], N=32, state=item['state'], output=item['output'],
                         error=item.get('error', ''),
                         **{k:stat.get(k) for k in ['Cd_mean', 'Cd_rms', 'Cl_mean', 'Cl_rms', 'St', 'St_from_periods']},
                         t_end_actual=summary.get('t_end_actual'),
                         rho_mean_final=summary.get('diagnostics', {}).get('rho_mean'),
                         max_mach_final=summary.get('diagnostics', {}).get('max_mach')))
    with (BATCH/'sweep_statistics.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    atomic_json(BATCH/'sweep_statistics.json', dict(scope=manifest['scope'], cases=rows))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    good = [r for r in rows if r['state'] == 'completed']
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    for ax, key, label in zip(axes.flat, ['Cd_mean', 'Cd_rms', 'Cl_rms', 'St'],
                             ['Mean Cd', 'Cd fluctuation RMS', 'Cl fluctuation RMS', 'St frequency estimate']):
        points = [(r['Re'], r[key]) for r in good if r[key] is not None]
        if points:
            ax.scatter(*zip(*points))
        ax.set(xlabel='Re', ylabel=label, xticks=RE_VALUES)
        ax.grid(alpha=.25)
    counts = {key:sum(r['state'] == key for r in rows) for key in ['completed', 'failed', 'pending']}
    fig.suptitle(f'N=32 native PyTorch CUDA sweep: {counts["completed"]}/6 completed; '
                 f'{counts["failed"]} failed\n2D BGK, fixed grid/domain; not a physical-convergence benchmark', fontsize=11)
    fig.savefig(BATCH/'sweep_statistics.png', dpi=180)
    plt.close(fig)


BATCH.mkdir(parents=True, exist_ok=False)
initial_bytes = CONFIG.read_bytes()
initial = runpy.run_path(str(CONFIG))
assert initial['N'] == 32 and initial['Re'] == 300
assert initial['t_end'] == 300 and initial['RESUME'] is None
assert initial['SAVE_GIF'] and initial['USE_CUDA_GRAPH'] and initial['DTYPE'] == 'float64'
(BATCH/'config_at_batch_start.py').write_bytes(initial_bytes)
manifest = dict(state='running', requested_reynolds=RE_VALUES, batch=str(BATCH),
                scope='Independent 2D BGK runs from the same initial condition, fixed N=32 and domain. '
                      'No silent stabilization or tuning; failures retained. High-Re 2D results are not 3D physical validation.',
                cases=[dict(Re=value, state='pending',
                            output=str(ROOT/'results'/f'{STAMP}_Re{value}_N32_forward')) for value in RE_VALUES])
status()
print('BATCH', BATCH, flush=True)
expected_config = initial_bytes
try:
    for item in manifest['cases']:
        value = item['Re']
        expected_config = set_reynolds(value, expected_config)
        (BATCH/f'config_Re{value}.py').write_bytes(expected_config)
        log_path = BATCH/f'Re{value}.log'
        smoke = ROOT/'results'/f'{STAMP}_Re{value}_N32_smoke'
        output = Path(item['output'])
        item.update(state='smoke_running', log=str(log_path), smoke=str(smoke),
                    config_sha256=hashlib.sha256(expected_config).hexdigest())
        status()
        print(f'START Re={value} N=32, independent initial condition, output={output}', flush=True)
        try:
            with log_path.open('xb') as log:
                execute(smoke, log, smoke=True)
                check = json.loads((smoke/'run_summary.json').read_text(encoding='utf-8'))
                assert check['case']['N'] == 32 and check['case']['Re'] == value
                assert check['backend'] == 'cuda_graph' and check['diagnostics']['finite']
                if CONFIG.read_bytes() != expected_config:
                    raise RuntimeError('Config changed externally during smoke')
                item.update(state='production_running', smoke_passed=True)
                status()
                execute(output, log, smoke=False)
            item['state'] = 'verifying'
            status()
            summary, statistics, verification = verify_case(output, expected_config, value)
            item.update(state='completed', summary=summary, statistics=statistics, verification=verification)
            print(f'COMPLETED Re={value}: Cd={statistics["Cd_mean"]}, Cl_rms={statistics["Cl_rms"]}, '
                  f'St={statistics["St"]}', flush=True)
        except Exception as exc:
            item.update(state='failed', error=str(exc), traceback=traceback.format_exc())
            for target in [output, smoke]:
                failure = target/'failure.json'
                if failure.is_file():
                    item.setdefault('solver_failures', []).append(json.loads(failure.read_text(encoding='utf-8')))
            print(f'FAILED Re={value}: {exc}; raw outputs/log retained, proceeding without model changes.', flush=True)
        status()
        summary_files()
        if CONFIG.read_bytes() != expected_config:
            raise RuntimeError('Config changed externally; remainder stopped to preserve user edits')
    assert len(manifest['cases']) == len(RE_VALUES)
    assert sorted(item['Re'] for item in manifest['cases']) == RE_VALUES
    manifest['state'] = 'completed' if all(item['state'] == 'completed' for item in manifest['cases']) else 'finished_with_failures'
    status()
    summary_files()
    print('BATCH_FINISHED', BATCH, flush=True)
    print(json.dumps([dict(Re=x['Re'], state=x['state'], output=x['output'], error=x.get('error'),
                           statistics=x.get('statistics')) for x in manifest['cases']], ensure_ascii=False, indent=2), flush=True)
except BaseException as exc:
    manifest.update(state='interrupted', error=str(exc), traceback=traceback.format_exc())
    status()
    traceback.print_exc()
    sys.exit(1)
if manifest['state'] != 'completed':
    sys.exit(2)
