"""PyTorch 圆柱正向求解：CUDA Graph / eager、诊断、快照及断点续算。

CUDA Graph 只用于正向；可微反演请运行 run_experiment.py inverse。
"""
import argparse
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
import time
import json

import numpy as np
import torch

from torch_solver import Case, CylinderTorch
from cuda_graph import CudaGraphForward
from checkpoints import save_checkpoint, load_checkpoint
from run_experiment import verify_sources, environment, sync, save_json
import config
from postprocess import save_results, capture_frame, save_animation_frames
from make_gif import save_gif

BASE = Path(__file__).resolve().parent


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    default_device = ('cuda' if torch.cuda.is_available() else 'cpu') if config.DEVICE == 'auto' else config.DEVICE
    p.add_argument('--device', choices=['cpu', 'cuda'], default=default_device)
    p.add_argument('--dtype', choices=['float64', 'float32'])
    backend = p.add_mutually_exclusive_group()
    backend.add_argument('--eager', action='store_true', dest='eager')
    backend.add_argument('--graph', action='store_false', dest='eager')
    p.set_defaults(eager=not config.USE_CUDA_GRAPH)
    for flag, name, kind in (('--N', 'N', int), ('--Re', 'Re', float), ('--U', 'U', float),
                             ('--Lx-D', 'Lx_D', float), ('--Ly-D', 'Ly_D', float),
                             ('--perturbation', 'perturbation', float)):
        p.add_argument(flag, dest=name, type=kind)
    p.add_argument('--t-end', type=float, default=config.t_end, help='absolute final t*, including before restart')
    p.add_argument('--sample-dt', type=float, help='force sampling interval t*; inherited on restart')
    p.add_argument('--stats-start', type=float, default=config.STATS_START)
    p.add_argument('--output', type=Path, default=config.OUTPUT)
    p.add_argument('--snapshots', action=argparse.BooleanOptionalAction, default=config.SAVE_SNAPSHOTS)
    p.add_argument('--gif', action=argparse.BooleanOptionalAction, default=config.SAVE_GIF)
    p.add_argument('--gif-fps', type=int, default=config.GIF_FPS)
    p.add_argument('--snapshot-dt', '--gif-dt', dest='snapshot_dt', type=float, default=config.GIF_DT)
    p.add_argument('--checkpoint-dt', type=float, default=config.CHECKPOINT_DT, help='periodic forward checkpoint interval t*; 0 disables periodic saves')
    p.add_argument('--resume', type=Path, default=config.RESUME, help='checkpoint.npz from an earlier run; creates a new output directory')
    args = p.parse_args(argv)

    if args.device not in ('cpu', 'cuda'):
        p.error("config.DEVICE must be 'auto', 'cpu' or 'cuda'")
    if args.gif and (isinstance(args.gif_fps, bool) or not isinstance(args.gif_fps, int) or not 1 <= args.gif_fps <= 100):
        p.error('gif_fps must be an integer in [1, 100]')
    collect_frames = args.snapshots or args.gif

    for name in ('t_end', 'snapshot_dt', 'checkpoint_dt'):
        value = getattr(args, name)
        if not np.isfinite(value) or (value < 0 if name == 'checkpoint_dt' else value <= 0):
            p.error(f'{name} must be finite and '+('nonnegative' if name == 'checkpoint_dt' else 'positive'))
    if args.sample_dt is not None and (not np.isfinite(args.sample_dt) or args.sample_dt <= 0):
        p.error('sample_dt must be finite and positive')
    if args.stats_start is not None and (not np.isfinite(args.stats_start) or args.stats_start < 0 or args.stats_start >= args.t_end):
        p.error('stats_start must be finite and in [0, t_end)')
    if args.device == 'cuda' and not torch.cuda.is_available():
        p.error('CUDA unavailable; use --device cpu')

    torch.set_num_threads(1)
    start_step = 0
    restored = None
    if args.resume:
        c, restored, previous_history, meta = load_checkpoint(args.resume)
        for name, value in asdict(c).items():
            requested = getattr(args, name)
            if requested is not None and requested != value:
                p.error(f'--resume requires unchanged {name}={value}')
        if args.dtype is not None and args.dtype != meta['dtype']:
            p.error('--resume requires unchanged dtype')
        args.dtype = meta['dtype']
        start_step, sample = meta['step'], meta['sample_steps']
        if args.sample_dt is not None and max(1, round(args.sample_dt*c.N/c.U)) != sample:
            p.error('--resume requires unchanged sampling cadence')
        mass_initial = meta['mass_initial']
        history = previous_history[previous_history[:, 0] % sample == 0].tolist()
    else:
        c = Case(**{name: getattr(args, name) if getattr(args, name) is not None else getattr(config, name)
                    for name in Case.__dataclass_fields__})
        args.dtype = args.dtype or config.DTYPE
        sample = max(1, round((args.sample_dt or config.sample_dt)*c.N/c.U))
    if args.dtype not in ('float32', 'float64'):
        p.error("DTYPE must be 'float32' or 'float64'")
    nt = int(np.ceil(args.t_end*c.N/c.U))
    if nt <= start_step:
        p.error('t_end must advance beyond the checkpoint step')
    frame = max(1, round(args.snapshot_dt*c.N/c.U))
    checkpoint_interval = max(1, round(args.checkpoint_dt*c.N/c.U)) if args.checkpoint_dt else 0

    verify_sources()
    begin = time.perf_counter()
    m = CylinderTorch(c, args.device, getattr(torch, args.dtype))
    tau = torch.tensor(c.tau, device=args.device, dtype=m.dtype)
    f = m.initial.clone() if restored is None else torch.tensor(restored, device=args.device, dtype=m.dtype)
    graph = CudaGraphForward(m, tau) if args.device == 'cuda' and not args.eager else None
    if graph:
        graph.reset(f)
    sync(args.device)
    setup = time.perf_counter()-begin
    d = m.diagnostics(f)
    if restored is None:
        mass_initial = d['fluid_mass']
        history = [[0, 0, 0, 0, d['rho_mean'], d['rho_min'], d['rho_max'], d['max_mach']]]
    out = args.output or BASE/'results'/(datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_forward')
    out.mkdir(parents=True, exist_ok=False)
    save_json(out/'arguments.json', {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()})

    frames, frame_steps, diagnostics = [], [], []
    def record_diagnostics(step, values):
        diagnostics.append(dict(step=step, t_star=step*c.U/c.N, **values,
                                relative_mass_change=(values['fluid_mass']-mass_initial)/mass_initial))

    def checkpoint_state(step):
        save_checkpoint(out/'checkpoint.npz', f.detach().cpu().numpy(), step, history,
                        c, args.dtype, sample, mass_initial)

    if collect_frames:
        frames.append(capture_frame(f.cpu().numpy(), m.solid_np, c.N, c.U))
        frame_steps.append(start_step)
    record_diagnostics(start_step, d)
    checkpoint_state(start_step)
    sync(args.device)
    begin = time.perf_counter()
    step = start_step
    print('OUTPUT', out, 'STEPS', start_step, '->', nt, 'backend', args.device, 'graph', bool(graph), flush=True)
    with torch.no_grad():
        while step < nt:
            end = min(nt, ((step//sample)+1)*sample)
            if collect_frames:
                end = min(end, ((step//frame)+1)*frame)
            if checkpoint_interval:
                end = min(end, ((step//checkpoint_interval)+1)*checkpoint_interval)
            if graph:
                f = graph.advance(end-step)
                fx, fy = graph.fx, graph.fy
            else:
                for _ in range(end-step):
                    f, fx, fy = m.step(f, tau)
            step = end
            if step % sample == 0 or step == nt:
                d = m.diagnostics(f)
                if not d['finite'] or d['rho_min'] < .5 or d['rho_max'] > 1.5 or d['max_mach'] > .5:
                    np.savez_compressed(out/'failed_state.npz', F=f.cpu().numpy(), step=step)
                    save_json(out/'failure.json', dict(step=step, reason='nonfinite or density/Mach threshold exceeded'))
                    raise FloatingPointError((step, d))
                scale = .5*c.U*c.U*c.N
                history.append([step, step*c.U/c.N, float(fx)/scale, float(fy)/scale,
                                d['rho_mean'], d['rho_min'], d['rho_max'], d['max_mach']])
                record_diagnostics(step, d)
                if step % (100*sample) == 0 or step == nt:
                    print(f'step={step}/{nt}, t*={step*c.U/c.N:.3f}, Cd={history[-1][2]:.6f}, Cl={history[-1][3]:.6f}', flush=True)
            if collect_frames and (step % frame == 0 or step == nt):
                frames.append(capture_frame(f.cpu().numpy(), m.solid_np, c.N, c.U))
                frame_steps.append(step)
            if (checkpoint_interval and step % checkpoint_interval == 0) or step == nt:
                checkpoint_state(step)
    sync(args.device)
    solve_seconds = time.perf_counter()-begin
    F, history = f.cpu().numpy(), np.asarray(history)
    begin = time.perf_counter()
    params = asdict(c) | dict(t_end=args.t_end, sample_dt=sample*c.U/c.N,
                             stats_start=args.t_end/2 if args.stats_start is None else args.stats_start)
    statistics = save_results(out, F, history, m.solid_np, params)
    if collect_frames:
        save_animation_frames(out, frames, frame_steps, m.solid_np, c.N, c.Re, c.U)
    gif_info = None
    gif_started = time.perf_counter()
    if args.gif:
        gif_info = save_gif(frames, frame_steps, c.N, c.Re, c.U, args.gif_fps, out)
    gif_seconds = time.perf_counter()-gif_started
    save_json(out/'diagnostics.json', dict(samples=diagnostics,
        scope='Fluid-node population sum; open boundaries permit mass exchange. This is NOT a closed-system conservation residual. Restart file contains previous force history; diagnostic samples and animation frames cover this invocation only.'))
    report = dict(environment=environment(), case=asdict(c), start_step=start_step, steps=nt,
        advanced_steps=nt-start_step, t_end_actual=nt*c.U/c.N,
        resumed_from=str(args.resume.resolve()) if args.resume else None,
        backend=args.device+('_graph' if graph else '_eager'), dtype=args.dtype,
        setup_seconds=setup, solve_and_diagnostics_seconds=solve_seconds,
        postprocess_seconds=time.perf_counter()-begin, diagnostics=d,
        force_statistics=statistics, gif=gif_info, gif_seconds=gif_seconds,
        snapshot_dt_actual=frame*c.U/c.N if collect_frames else None,
        relative_mass_change=(d['fluid_mass']-mass_initial)/mass_initial,
        unchanged_source_files=verify_sources(), snapshots=len(frames),
        scope='Forward implementation check; NOT grid/domain/statistical convergence. Timing includes diagnostics, snapshots and checkpoint I/O. Near-wall vorticity with solid-crossing stencils is masked.')
    save_json(out/'run_summary.json', report)
    print(json.dumps(report, indent=2), flush=True)
    return out


if __name__ == '__main__':
    main()
