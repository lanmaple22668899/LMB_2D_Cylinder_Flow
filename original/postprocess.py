# -*- coding: utf-8 -*-
"""后处理：流场变量、数值文件以及最终流场/升阻力图。"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from solver import macroscopic
from plot_layout import flow_figure
from force_stats import save_force_statistics


def capture_frame(F, solid, N, U):
    """提取真实时刻的速度和涡量，单精度副本不修改求解器状态。"""
    rho, ux, uy = macroscopic(F)
    speed = np.hypot(ux, uy)/U
    vort = (np.gradient(uy, axis=1)-np.gradient(ux, axis=0))*N/U
    fields = np.array([speed, vort], dtype=np.float32)
    fields[:, solid] = np.nan
    return fields


def save_results(out, F, history, cylinder, parameters):
    N, Re, U = parameters['N'], parameters['Re'], parameters['U']
    Ny, Nx = cylinder.shape
    # 将圆心随结果保存；独立后处理不依赖之后修改的 config。
    parameters = dict(parameters)
    parameters.setdefault('center_x_D', (Nx-1)/N/4)
    parameters.setdefault('center_y_D', (Ny-1)/N/2)
    Nt = int(history[-1, 0])
    # 5. 保存结果：原始分布、力时序、速度/涡量及两张图。
    history = np.asarray(history)
    np.savetxt(out/'history.csv', history, delimiter=',', comments='',
               header='step,t_star,Cd,Cl,rho_mean,rho_min,rho_max,ma_max')
    np.savez_compressed(out/'final_state.npz', F=F, step=Nt, **parameters)
    rho, ux, uy = macroscopic(F)
    vort = (np.gradient(uy, axis=1)-np.gradient(ux, axis=0))*N/U
    ux[cylinder] = np.nan
    uy[cylinder] = np.nan
    vort[cylinder] = np.nan
    np.savez_compressed(out/'fields.npz', x_mm=np.arange(Nx)*40/N,
        y_mm=np.arange(Ny)*40/N, rho=rho, ux_over_U=ux/U, uy_over_U=uy/U,
        vorticity_star=vort, solid=cylinder)
    fig, _, stamp = flow_figure((np.hypot(ux, uy)/U, vort), N, Re,
                               (parameters['center_x_D'], parameters['center_y_D']))
    stamp.set_text(f'$t^*$ = {Nt*U/N:.3f}')
    fig.savefig(out/'flow.png', dpi=300)
    plt.close(fig)
    save_force_statistics(out, history, parameters.get('stats_start'))
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(9, 5), constrained_layout=True)
    for ax, column, label in zip(axes, (2, 3), ('Cd', 'Cl')):
        ax.plot(history[:, 1], history[:, column])
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel('t* = t U / D')
    fig.savefig(out/'coefficients.png', dpi=150)
    plt.close(fig)


def save_animation_frames(out, frames, steps, solid, N, Re, U):
    """保存每一帧的原始数值与实际帧时刻，便于核对或重新绘图。"""
    np.savez_compressed(out/'animation_frames.npz', fields=np.asarray(frames),
                        steps=steps, t_star=np.asarray(steps)*U/N,
                        solid=solid, N=N, Re=Re, U=U,
                        center_x_D=(solid.shape[1]-1)/N/4,
                        center_y_D=(solid.shape[0]-1)/N/2,
                        field_names=['speed_over_U', 'vorticity_star'])


if __name__ == '__main__':
    # 读取已有计算结果，独立重新生成数值场文件和静态图。
    import argparse
    from pathlib import Path
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path, help='directory containing final_state.npz and history.csv')
    args = parser.parse_args()
    with np.load(args.run_dir/'final_state.npz', allow_pickle=False) as data:
        parameters = {key: data[key].item() for key in
                      ('N', 'Re', 'U', 't_end', 'sample_dt', 'perturbation')}
        F = data['F'].copy()
        if 'stats_start' in data:
            parameters['stats_start'] = data['stats_start'].item()
        # 旧结果没有域尺寸参数时，从网格形状恢复实际尺寸。
        for key, nodes in (('Lx_D', F.shape[1]), ('Ly_D', F.shape[0])):
            parameters[key] = data[key].item() if key in data else (nodes-1)/parameters['N']
        # 旧结果使用固定圆心 (2.5D,1.25D)，不能按新规则移动。
        for key, legacy in (('center_x_D', 2.5), ('center_y_D', 1.25)):
            parameters[key] = data[key].item() if key in data else legacy
    history = np.loadtxt(args.run_dir/'history.csv', delimiter=',', skiprows=1, ndmin=2)
    yy, xx = np.mgrid[:F.shape[0], :F.shape[1]]
    N = parameters['N']
    solid = ((xx-parameters['center_x_D']*N)**2
             +(yy-parameters['center_y_D']*N)**2 <= (0.5*N)**2)
    save_results(args.run_dir, F, history, solid, parameters)
