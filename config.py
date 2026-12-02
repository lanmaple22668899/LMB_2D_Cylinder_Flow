# -*- coding: utf-8 -*-
"""圆柱正向计算的集中参数；修改后运行同目录 cylinder_torch.py。

命令行参数优先于本文件。续算时，几何/物性/精度/采样节奏继承断点。
original/config.py 是受哈希保护的原始快照，请勿修改。
反演与性能实验仍通过 run_experiment.py 的命令行单独设置。
"""

# 一、物理与网格参数
N = 16                      # 圆柱直径格子数，必须是 >= 8 的偶整数
Re = 100.0                  # 雷诺数；黏度自动由 nu = U*N/Re 计算
U = 0.03                    # 入口速度（格子单位），0 < U <= 0.08
Lx_D = 50                 # 计算域长度 / 圆柱直径 D
Ly_D = 25                  # 计算域高度 / 圆柱直径 D
# 圆心自动位于实际域长的 1/4、域高的 1/2，无需另改绘图参数。
perturbation = 0.001        # 初始横向速度微扰幅值 / U；0 关闭微扰

# 二、计算时间及力统计（t* = step*U/N，均不是秒）
t_end = 300.0              # 累计终止时刻；与 NumPy 对照结果一致
sample_dt = 0.05           # 力系数采样间隔，会取整为实际格子步数
STATS_START = None         # None：取后半段；当前统计窗为 t*=150~300，与 NumPy 一致

# 三、执行方式
DEVICE = 'auto'            # 'auto'：有 CUDA 用 CUDA，否则 CPU；或 'cuda'/'cpu'
DTYPE = 'float64'          # 'float64' 推荐；'float32' 为近似精度方案
USE_CUDA_GRAPH = True      # CUDA 正向加速；CPU 时自动使用 eager

# 四、结果与断点
OUTPUT = None              # None：自动新建 results/时间戳目录；指定目录必须不存在
SAVE_GIF = True            # True：计算结束自动输出 flow.gif，同时保存原始动画快照
GIF_DT = 1.0               # GIF/快照的模拟时间间隔 t*，不是播放间隔
GIF_FPS = 15               # GIF 播放帧率，不影响数值计算
SAVE_SNAPSHOTS = False     # SAVE_GIF=False 时，设 True 仍单独保留数值快照
CHECKPOINT_DT = 10.0       # 周期断点间隔 t*；0 关闭周期保存，终点仍保存
RESUME = None              # 新计算保持 None；续算可填已有 checkpoint.npz 路径
