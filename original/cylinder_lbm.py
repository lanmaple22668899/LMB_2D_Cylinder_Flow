# -*- coding: utf-8 -*-
"""运行入口：读取参数 → 求解 → 后处理 → GIF。"""
from datetime import datetime
from pathlib import Path
import math
import config
from solver import solve
from postprocess import capture_frame, save_results, save_animation_frames
from make_gif import save_gif


def main():
    parameters = dict(N=config.N, Re=config.Re, U=config.U, t_end=config.t_end,
                      sample_dt=config.sample_dt, perturbation=config.perturbation,
                      Lx_D=config.Lx_D, Ly_D=config.Ly_D)
    stats_start = .5*config.t_end if config.STATS_START is None else config.STATS_START
    if not math.isfinite(stats_start) or not 0 <= stats_start < config.t_end:
        raise ValueError('STATS_START 必须在 [0, t_end) 内，或设为 None。')
    if config.SAVE_GIF and (not isinstance(config.GIF_FPS, int) or not 1 <= config.GIF_FPS <= 100):
        raise ValueError('GIF_FPS 必须为 1~100 的整数。')
    if config.OUTPUT is None:
        out = Path(__file__).parent/'results'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    else:
        out = Path(config.OUTPUT)
    out.mkdir(parents=True, exist_ok=False)  # 拒绝覆盖已有结果
    print(f'output={out}', flush=True)

    frames, steps = [], []

    def collect_frame(F, step, solid):
        # 求解器只通知当前状态；后处理将其转换为独立的显示数据。
        frames.append(capture_frame(F, solid, config.N, config.U))
        steps.append(step)

    F, history, solid = solve(**parameters, frame_dt=config.GIF_DT,
                              on_frame=collect_frame if config.SAVE_GIF else None)
    save_results(out, F, history, solid, parameters | dict(stats_start=stats_start))
    if config.SAVE_GIF:
        save_animation_frames(out, frames, steps, solid, config.N, config.Re, config.U)
        save_gif(frames, steps, config.N, config.Re, config.U, config.GIF_FPS, out)
    return F, history, out


if __name__ == '__main__':
    main()
