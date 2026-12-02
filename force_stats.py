"""升阻力统计和脱涡主频估计；输入为 history.csv 的八列数据。"""
import csv
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def force_statistics(history, start=None):
    """返回所选时间窗的统计量；RMS 指去均值脉动，St 只是频率估计。"""
    data = np.asarray(history, dtype=float)
    if data.ndim != 2 or data.shape[1] != 8 or not len(data):
        raise ValueError('history 必须是非空的八列数组。')
    if not np.isfinite(data).all() or np.any(np.diff(data[:, 1]) <= 0):
        raise ValueError('history 必须为有限数值，且时间严格递增。')
    start = .5*data[-1, 1] if start is None else float(start)
    if not np.isfinite(start) or start < 0:
        raise ValueError('统计起点必须为非负有限数值。')
    result = dict(stats_start=start, window_start=None, window_end=None,
                  n_samples=0, Cd_mean=None, Cd_rms=None, Cl_mean=None, Cl_rms=None,
                  Cd_rms_total=None, Cl_rms_total=None, St=None,
                  St_fft_candidate=None, St_from_periods=None, period_cv=None,
                  peak_power_fraction=None, fft_resolution=None, complete_periods=0,
                  rms_definition='sqrt(mean((C - mean(C))**2))',
                  status='insufficient_data', warnings=[])
    notes = result['warnings']
    # 第零步的力是占位值，必须排除。末步若不在等间隔采样点上也排除，
    # 避免短末区间被赋予完整样本权重，并保证 FFT 的等间隔前提。
    data = data[data[:, 0] > 0]
    if len(data) >= 3:
        dt = float(np.median(np.diff(data[:, 1])))
        if not np.isclose(data[-1, 1]-data[-2, 1], dt, rtol=1e-6, atol=1e-12):
            if data[-1, 1]-data[-2, 1] < dt:
                data = data[:-1]
                notes.append('Excluded the final off-cadence sample.')
    data = data[data[:, 1] >= start]
    result['n_samples'] = len(data)
    if len(data) < 2:
        notes.append('Fewer than two samples in the statistics window.')
        return result
    t, cd, cl = data[:, 1], data[:, 2], data[:, 3]
    result.update(window_start=float(t[0]), window_end=float(t[-1]))
    dt = float(np.mean(np.diff(t)))
    if not np.allclose(np.diff(t), dt, rtol=1e-6, atol=1e-12):
        notes.append('Nonuniform sampling: statistics and St not computed.')
        return result
    for name, values in (('Cd', cd), ('Cl', cl)):
        mean = float(np.mean(values))
        result[name+'_mean'] = mean
        result[name+'_rms'] = float(np.sqrt(np.mean((values-mean)**2)))
        # 同时保存原信号 RMS，以免与脉动 RMS 混淆。
        result[name+'_rms_total'] = float(np.sqrt(np.mean(values**2)))
    result['status'] = 'window_statistics_only'
    if len(t) < 32:
        notes.append('St unavailable: fewer than 32 samples.')
        return result
    # 去线性趋势后加 Hann 窗；t*=tU/D，故其频率直接等于 St=fD/U。
    x = t-t.mean()
    residual = cl-cl.mean()-x*np.dot(x, cl-cl.mean())/np.dot(x, x)
    if np.sqrt(np.mean(residual**2)) <= max(1e-6, abs(cl.mean())*1e-8):
        notes.append('St unavailable: lift fluctuation below the 1e-6 noise floor.')
        return result
    power = np.abs(np.fft.rfft(residual*np.hanning(len(t))))**2
    power[0] = 0
    k = int(np.argmax(power))
    df = 1/(len(t)*dt)
    result['fft_resolution'] = float(df)
    if k <= 1 or k >= len(power)-1:
        notes.append('St unavailable: spectral peak too close to zero or Nyquist.')
        return result
    a, b, c = np.log(np.maximum(power[k-1:k+2], np.finfo(float).tiny))
    denominator = a-2*b+c
    offset = np.clip(.5*(a-c)/denominator, -.5, .5) if denominator < 0 else 0.
    st = float((k+offset)*df)
    result['St_fft_candidate'] = st
    # 独立检查向上过零周期，避免把趋势或宽带噪声误当成脱涡频率。
    indices = np.flatnonzero((residual[:-1] <= 0) & (residual[1:] > 0))
    crossings = t[indices]-residual[indices]*dt/(residual[indices+1]-residual[indices])
    periods = np.diff(crossings)
    result['complete_periods'] = len(periods)
    if len(periods) < 3 or 1/(st*dt) < 8:
        notes.append('St unavailable: need >=3 complete periods and >=8 samples per period.')
        return result
    period_st = 1/np.mean(periods)
    period_cv = float(np.std(periods)/np.mean(periods))
    peak_fraction = float(power[k-1:k+2].sum()/power.sum())
    result.update(St_from_periods=float(period_st), period_cv=period_cv,
                  peak_power_fraction=peak_fraction)
    if (period_cv > .2
            or abs(st-period_st) > max(2*df, .1*period_st)
            or peak_fraction < .5):
        notes.append('St unavailable: no consistent dominant shedding period.')
        return result
    result['St'] = st
    result['status'] = 'frequency_estimate'
    # 仅做粗略漂移提示；通过它不等价于统计收敛或物理验证。
    for name, values in (('Cd', cd), ('Cl', cl)):
        first, second = np.array_split(values, 2)
        scale = max(np.std(first), np.std(second), 1e-6)
        mean_scale = max(abs(first.mean()), abs(second.mean()), scale) if name == 'Cd' else scale
        if (abs(first.mean()-second.mean())/mean_scale > .2
                or abs(first.std()-second.std())/scale > .2):
            notes.append(f'{name} changes between window halves; stationarity not established.')
    return result


def save_force_statistics(out, history, start=None):
    """保存与表头示例对应的图片、CSV 和含定义/诊断信息的 JSON。"""
    result = force_statistics(history, start)
    (out/'force_statistics.json').write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    keys = ('Cd_mean', 'Cd_rms', 'Cl_rms', 'St', 'Cl_mean', 'Cd_rms_total',
            'Cl_rms_total', 'stats_start', 'window_start', 'window_end',
            'n_samples', 'fft_resolution', 'complete_periods', 'status')
    with (out/'force_statistics.csv').open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerow({key: result[key] for key in keys})
    def display(value):
        return 'N/A' if value is None else f'{value:.5f}'
    print('Force statistics: ' + ', '.join(f'{key}={display(result[key])}'
          for key in ('Cd_mean', 'Cd_rms', 'Cl_rms', 'St')), flush=True)
    for note in result['warnings']:
        print('Statistics note: '+note, flush=True)

    # 三线表：前三列为力系数，第四列为 St；脚注明确时间窗和统计口径。
    with plt.rc_context({'font.family': 'DejaVu Serif', 'mathtext.fontset': 'dejavuserif'}):
        fig = plt.figure(figsize=(8.2, 2.65), dpi=150, facecolor='white')
        ax = fig.add_axes([.06, .34, .88, .60])
        ax.set(xlim=(0, 4), ylim=(0, 1))
        ax.axis('off')
        ax.hlines([.98, .44, .04], 0, 4, colors='#303030', linewidths=[1.1, .7, 1.1])
        ax.hlines(.72, .08, 2.92, colors='#303030', linewidth=.6)
        ax.text(1.5, .86, 'Force coefficient', ha='center', va='center', fontsize=16)
        ax.text(3.5, .73, r'$St$', ha='center', va='center', fontsize=19)
        for i, label in enumerate((r'$\overline{C_D}$', r'$C_{D,\mathrm{rms}}$', r'$C_{L,\mathrm{rms}}$')):
            ax.text(i+.5, .58, label, ha='center', va='center', fontsize=18)
        for i, key in enumerate(('Cd_mean', 'Cd_rms', 'Cl_rms', 'St')):
            ax.text(i+.5, .23, display(result[key]), ha='center', va='center', fontsize=17)
        if result['window_start'] is None:
            window = f'Requested start: t* = {result["stats_start"]:g}; insufficient samples'
        else:
            window = (f'Window: t* = {result["window_start"]:.3f}–{result["window_end"]:.3f}'
                      f'  |  {result["n_samples"]} samples')
        fig.text(.06, .255, window, fontsize=9)
        fig.text(.06, .165, 'RMS: fluctuations about the window mean. St: lift-frequency estimate.', fontsize=9)
        note = ('Window estimates; statistical stationarity not established.' if result['St'] is not None
                else 'St unavailable: insufficient or nonperiodic lift data; see JSON for details.')
        fig.text(.06, .075, note, fontsize=9, color='#555555')
        fig.savefig(out/'force_statistics.png', dpi=300)
        plt.close(fig)
    return result


if __name__ == '__main__':
    import argparse
    from pathlib import Path
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--start', type=float, default=None, help='start time t*; default: last half')
    args = parser.parse_args()
    history = np.loadtxt(args.run_dir/'history.csv', delimiter=',', skiprows=1, ndmin=2)
    save_force_statistics(args.run_dir, history, args.start)
