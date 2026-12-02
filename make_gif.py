"""将主程序的真实计算快照绘制为 GIF，不插值生成中间流场。"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from plot_layout import flow_figure


def save_gif(frames, steps, N, Re, U, fps, out, center_D=None):
    Ny, Nx = frames[0].shape[-2:]
    if center_D is None:
        center_D = ((Nx-1)/N/4, (Ny-1)/N/2)
    # 全程固定色标，避免颜色随每一帧的极值跳动。
    fig, images, stamp = flow_figure(frames[0], N, Re, center_D, speed_max=1.8, dpi=100)
    pictures = []
    for step, frame in zip(steps, frames):
        for image, field in zip(images, frame):
            image.set_data(field)
        stamp.set_text(f'$t^*$ = {step*U/N:.3f}')
        fig.canvas.draw()
        # 转成调色板图片再存入列表，降低动画合成占用的内存。
        rgba = np.asarray(fig.canvas.buffer_rgba())
        pictures.append(Image.fromarray(rgba).convert('RGB').convert('P', palette=Image.Palette.ADAPTIVE))
    plt.close(fig)
    pictures[0].save(out/'flow.gif', save_all=True, append_images=pictures[1:],
                     duration=max(10, round(100/fps)*10), loop=0, disposal=2, optimize=False)
    for picture in pictures:
        picture.close()
    print(f'GIF: {out/"flow.gif"} ({len(frames)} frames)', flush=True)


if __name__ == '__main__':
    # 直接重绘已有快照，不必重新求解流场。
    import argparse
    from pathlib import Path
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path, help='directory containing animation_frames.npz')
    parser.add_argument('--fps', type=int, default=15)
    args = parser.parse_args()
    if not 1 <= args.fps <= 100:
        parser.error('fps must be in [1,100]')
    with np.load(args.run_dir/'animation_frames.npz', allow_pickle=False) as data:
        center_D = (float(data['center_x_D']), float(data['center_y_D'])) \
            if 'center_x_D' in data and 'center_y_D' in data else (2.5, 1.25)
        save_gif(data['fields'], data['steps'], int(data['N']), float(data['Re']),
                 float(data['U']), args.fps, args.run_dir, center_D=center_D)
