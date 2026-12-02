# -*- coding: utf-8 -*-
"""集中修改参数；运行入口是 cylinder_lbm.py。"""
N = 16                      # 圆柱直径包含的格子数，必须为 >= 8 的偶整数
Lx_D = 50                  # 流体域长度 / 圆柱直径 D，例如 10 表示 10D
Ly_D = 25                   # 流体域高度 / 圆柱直径 D，例如 2.5 表示 2.5D
# 圆心随实际域尺寸改变：x = 域长/4，y = 域高/2（上下居中）。
# 格子区间数为 Lx_D*N、Ly_D*N 四舍五入后的整数，节点数再加 1。
Re = 100.0                  # 雷诺数
U = 0.03                    # 入口速度，格子单位
t_end = 300.0               # 结束时间 t* = step*U/N，不是秒
sample_dt = 0.05            # 力系数采样间隔，单位也是 t*
STATS_START = None          # 统计起点 t*；None 取后半段，也可填 100.0 等数值
perturbation = 0.001        # 初始横向扰动幅值 / U；0 表示关闭
OUTPUT = None               # None：新建 results/时间戳；或填写新目录路径
SAVE_GIF = True              # 是否输出 GIF
GIF_DT = 1.0                # 动画快照的模拟时间间隔 t*
GIF_FPS = 15                # 播放帧率，不影响数值计算
