"""静态流场和 GIF 共用的版式；只负责显示，不改变计算数据。"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


def flow_figure(fields, N, Re, center_D, *, speed_max=None, dpi=150):
    """返回画布、两个图像对象及时间标签。几何始终保持 x/y 等比例。"""
    Ny, Nx = fields[0].shape
    lx, ly = (Nx-1)/N, (Ny-1)/N
    ratio = lx/ly
    stacked = ratio >= 1.6
    # 以英寸安排数据区和固定留白，避免 equal aspect 挤出大片空白。
    panel_w = 8.2 if stacked else min(4.0, 5.0*ratio)
    panel_h = panel_w/ratio
    left, bottom, top = .68, .58, 1.03
    cb_gap, cb_w, right = .18, .14, .84
    gap = .48 if stacked else 1.62
    width = left + panel_w + cb_gap + cb_w + right
    height = bottom + panel_h + top
    if stacked:
        height += panel_h + gap
    else:
        width += panel_w + gap

    style = {'font.family': 'DejaVu Sans', 'font.size': 10,
             'axes.labelsize': 10, 'xtick.labelsize': 9, 'ytick.labelsize': 9,
             'axes.edgecolor': '#53606b', 'axes.linewidth': .7,
             'text.color': '#24313b', 'axes.labelcolor': '#24313b',
             'xtick.color': '#53606b', 'ytick.color': '#53606b',
             'mathtext.fontset': 'dejavusans'}
    with plt.rc_context(style):
        fig = plt.figure(figsize=(width, height), dpi=dpi, facecolor='white')
        fig.text(left/width, 1-.20/height, 'Cylinder wake', fontsize=15,
                 weight='bold', va='top')
        fig.text(left/width, 1-.51/height,
                 f'Re = {Re:g}   |   N = {N}   |   Domain: {lx:g}D × {ly:g}D',
                 fontsize=9, color='#596774', va='top')
        stamp = fig.text((width-right)/width, 1-.22/height, '',
                         fontsize=11, ha='right', va='top')
        if speed_max is None:
            speed_max = max(.1, np.ceil(np.nanmax(fields[0])*10)/10)
        images, axes = [], []
        for i, (field, label, cmap, limits, cbar_label) in enumerate(zip(
                fields, ('(a)  Speed magnitude', '(b)  Vorticity (solid-crossing stencils masked)'),
                ('viridis', 'RdBu_r'), ((0, speed_max), (-5, 5)),
                (r'$|\mathbf{u}|/U$', r'$\omega_z D/U$'))):
            x = left if stacked else left + i*(panel_w+gap)
            y = bottom + (1-i)*(panel_h+gap) if stacked else bottom
            ax = fig.add_axes([x/width, y/height, panel_w/width, panel_h/height],
                              sharex=axes[0] if stacked and axes else None)
            half_cell = .5/N
            image = ax.imshow(field, origin='lower', extent=(-half_cell, lx+half_cell, -half_cell, ly+half_cell),
                              cmap=plt.get_cmap(cmap).with_extremes(bad='#85898d'),
                              vmin=limits[0], vmax=limits[1],
                              interpolation='nearest', aspect='equal')
            ax.set(xlim=(0, lx), ylim=(0, ly))
            ax.add_patch(plt.Circle(center_D, .5,
                                   facecolor='#85898d', edgecolor='#50565c', lw=.6))
            ax.set_title(label, loc='left', fontsize=11, weight='bold', pad=9)
            ax.set_ylabel('y / D', labelpad=6)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
            ax.tick_params(direction='out', length=3, width=.65)
            if stacked and i == 0:
                ax.tick_params(labelbottom=False)
            else:
                ax.set_xlabel('x / D', labelpad=6)
            cax = fig.add_axes([(x+panel_w+cb_gap)/width, y/height,
                               cb_w/width, panel_h/height])
            # 涡量保留 ±5 的显示范围；两端三角明确提示超出色标的数值。
            colorbar = fig.colorbar(image, cax=cax, extend='both' if i else 'max')
            colorbar.set_label(cbar_label, labelpad=9)
            colorbar.locator = MaxNLocator(nbins=5)
            colorbar.update_ticks()
            colorbar.outline.set_linewidth(.6)
            colorbar.ax.tick_params(length=2.5, width=.6, labelsize=9)
            images.append(image)
            axes.append(ax)
    return fig, images, stamp
