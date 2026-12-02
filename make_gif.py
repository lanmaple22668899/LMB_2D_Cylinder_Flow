"""用真实速度/涡量快照生成 GIF；支持单独重绘，不重新求解流场。

用法：python make_gif.py <含 animation_frames.npz 的结果目录> --fps 15
"""
import argparse
from numbers import Integral
from pathlib import Path
import os
import tempfile

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

import config
from plot_layout import flow_figure


def save_gif(frames, steps, N, Re, U, fps, out, center_D=None):
    if isinstance(fps, bool) or not isinstance(fps, Integral) or not 1 <= fps <= 100:
        raise ValueError('fps must be an integer in [1, 100]')
    steps = np.asarray(steps)
    if not len(frames) or steps.ndim != 1 or len(frames) != len(steps):
        raise ValueError('frames and steps must have the same nonzero length')
    if not np.isfinite(steps).all() or np.any(steps < 0) or np.any(steps % 1) or np.any(np.diff(steps) <= 0):
        raise ValueError('steps must be nonnegative, integral and strictly increasing')
    shape = np.shape(frames[0])
    if len(shape) != 3 or shape[0] != 2 or min(shape[1:]) < 2:
        raise ValueError('Each frame must have shape (2, ny, nx)')
    for field in frames:
        if np.shape(field) != shape or np.isinf(field).any() or not np.isfinite(field[0]).any():
            raise ValueError('Invalid animation field or inconsistent frame shape')
    Ny, Nx = shape[-2:]
    if center_D is None:
        center_D = ((Nx-1)/N/4, (Ny-1)/N/2)
    # 全程固定色标；不在求解结果之间插值，也不生成虚构中间流场。
    speed_max = max(.1, np.ceil(max(float(np.nanmax(frame[0])) for frame in frames)*10)/10)
    fig, images, stamp = flow_figure(frames[0], N, Re, center_D, speed_max=speed_max, dpi=100)
    pictures = []
    temporary = None
    path = Path(out)/'flow.gif'
    duration = max(10, round(100/fps)*10)  # GIF 时间精度为 10 ms
    try:
        for step, frame in zip(steps, frames):
            for artist, field in zip(images, frame):
                artist.set_data(field)
            stamp.set_text(f'$t^*$ = {step*U/N:.3f}')
            fig.canvas.draw()
            rgba = np.asarray(fig.canvas.buffer_rgba())
            pictures.append(Image.fromarray(rgba).convert('RGB').convert('P', palette=Image.Palette.ADAPTIVE))
        fd, temporary = tempfile.mkstemp(prefix='flow_', suffix='.gif.tmp', dir=path.parent)
        os.close(fd)
        pictures[0].save(temporary, format='GIF', save_all=True, append_images=pictures[1:],
                         duration=duration, loop=0, disposal=2, optimize=False)
        os.replace(temporary, path)
        info = dict(file=path.name, frames=len(pictures), width=pictures[0].width,
                    height=pictures[0].height, requested_fps=int(fps),
                    frame_duration_ms=duration, actual_fps=1000/duration,
                    start_t_star=float(steps[0]*U/N), end_t_star=float(steps[-1]*U/N),
                    playback='Uniform presentation cadence; exact simulation steps/times are stored in animation_frames.npz.')
    finally:
        plt.close(fig)
        for picture in pictures:
            picture.close()
        if temporary is not None and os.path.exists(temporary):
            os.unlink(temporary)
    print(f'GIF: {path} ({len(frames)} frames)', flush=True)
    return info


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--fps', type=int, default=config.GIF_FPS)
    args = parser.parse_args(argv)
    if not 1 <= args.fps <= 100:
        parser.error('fps must be in [1, 100]')
    with np.load(args.run_dir/'animation_frames.npz', allow_pickle=False) as data:
        center = (float(data['center_x_D']), float(data['center_y_D'])) \
            if 'center_x_D' in data and 'center_y_D' in data else None
        return save_gif(data['fields'], data['steps'], int(data['N']), float(data['Re']),
                        float(data['U']), args.fps, args.run_dir, center_D=center)


if __name__ == '__main__':
    main()
