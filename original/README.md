# 圆柱绕流：便于阅读的简化副本

原算例在 `../cylinder_uniform_20261012`，本目录独立运行。参考 `../test_case_online.py` 的数组写法，使用 `F[y,x,k]` 三维数组；按职责分成独立模块，保留容易顺着阅读的数值主循环。

| 文件 | 职责 |
|---|---|
| `config.py` | 集中设置计算参数、输出目录和 GIF 参数 |
| `solver.py` | 几何、初始化、BGK 碰撞、迁移、边界、升阻力和稳定性检查 |
| `postprocess.py` | 计算显示变量，保存数值结果，绘制最终流场和力系数图 |
| `make_gif.py` | 将后处理的真实计算快照绘制为 GIF |
| `plot_layout.py` | 静态流场与 GIF 共用的自适应版式、坐标轴和色条 |
| `force_stats.py` | 平均力系数、脉动 RMS、St 估计及汇总表输出 |
| `cylinder_lbm.py` | 主入口，仅组织参数、求解、后处理和动画输出 |

建议按 `config.py → cylinder_lbm.py → solver.py → postprocess.py → make_gif.py` 的顺序阅读。求解器只依赖 NumPy，不负责读写文件或绘图；动画通过可选回调读取计算状态，显示数据使用独立副本。

修改 `config.py` 的 `N`、`Re`、`U`、`t_end` 等参数即可。`N` 是每个圆柱直径的网格数；`t_end` 和 `sample_dt` 是无量纲时间 `t* = step*U/N`，不是秒。默认参数沿用原算例；初次阅读和试运行可将 `t_end` 改成 `1.0`，短时间结果仅用于观察程序流程。

在本目录运行，可使用原算例已有的 Python 环境：

```powershell
..\cylinder_uniform_20261012\.venv\Scripts\python.exe cylinder_lbm.py
```

独立安装只需要 `requirements.txt` 中的 NumPy、Matplotlib 和 Pillow。代码使用直接的 NumPy 数组操作，取消了 Numba，长时间计算会比原版慢。

在 `config.py` 中按圆柱直径 `D` 的倍数指定流体域大小：

```python
Lx_D = 10.0  # x 方向长度为 10D
Ly_D = 5.0   # y 方向高度为 5D；原始算例为 2.5D
```

当前配置保留本次修改前代码实际使用的 10D × 5D。圆心自动取实际域长的 1/4、域高的 1/2，上下居中；圆柱直径保持不变。例如 10D × 5D 时圆心为 (2.5D,2.5D)，12D × 4D 时为 (3D,2D)。初始尾流扰动始终位于圆心下游 1D，并与圆心等高。网格间距为 `dx = dy = D/N`，区间数按 `floor(Lx_D*N + 0.5)`、`floor(Ly_D*N + 0.5)` 取整，节点数再加 1。例如 `N=16`、域为 10D × 5D 时，网格为 161 × 81。非整数区间数会取整，实际域尺寸最多偏离指定值半个格距，运行时会打印实际尺寸。数值场坐标、静态图及 GIF 仍沿用 `D=40 mm` 的显示换算，并按实际网格尺寸绘制（此例为 400 × 200 mm）。圆柱表面与各外边界须至少相隔两个格距，否则报错。`final_state.npz` 保存指定的 `Lx_D`、`Ly_D` 以及实际圆心 `center_x_D`、`center_y_D`；实际域尺寸也可由数组形状和 `N` 恢复。动画快照也保存圆心。独立重绘时读取已存圆心；旧结果没有圆心参数则沿用旧版固定位置 (2.5D,1.25D)。

数值模型：D2Q9–BGK；圆柱采用解析交点 Bouzidi 插值反弹；入口均匀速度；上下为开放侧边界；出口密度与速度一起作对流更新。参考脚本中的 `np.roll` 会产生周期回卷，故这里用非周期切片迁移，保留目标算例的边界条件。

结果自动保存到新的 `results/时间戳/` 目录，包括：

- `history.csv`：升阻力系数、密度和 Mach 时序；第 0 行力为占位值。
- `final_state.npz`：最终分布函数和计算参数。
- `fields.npz`：最终速度、密度和涡量。
- `flow.png`、`coefficients.png`：流场和力系数图。
- `force_statistics.png`：四列表格，依次为平均阻力系数、阻力脉动 RMS、升力脉动 RMS、St。
- `force_statistics.csv`、`force_statistics.json`：上述数值、实际统计区间、样本数及统计定义；JSON 还包含频率估计诊断。
- `flow.gif`：速度场和涡量随时间变化的动画，使用固定色标。
- `animation_frames.npz`：动画的真实计算快照、步数和无量纲时间，供核对。

动画默认开启。在 `config.py` 中设 `SAVE_GIF=False` 可关闭；`GIF_DT` 控制计算时间上的帧间隔，`GIF_FPS` 控制播放速度。动画包含初始帧和最终帧，不插值生成中间流场；实际帧时刻按整数步取整，以快照中的 `steps` 和 `t_star` 为准。

流场图与 GIF 使用统一版式：长宽比不小于 1.6 时上下排列、共享横坐标；较接近方形或纵长的域左右排列。画布随域长宽比调整，始终保持 x/y 等比例；色条紧邻流场，标题、参数和时间置于独立的顶部区域。静态速度色标从 0 到当前最大值向上取整至 0.1，GIF 速度色标固定为 0～1.8；涡量色标均保留 −5～5，色条端部三角表示超出范围的颜色延伸。

已有结果可独立后处理或重绘 GIF，无需重新求解（下面的目录替换为实际结果目录）：

```powershell
..\cylinder_uniform_20261012\.venv\Scripts\python.exe postprocess.py results\某次运行
..\cylinder_uniform_20261012\.venv\Scripts\python.exe make_gif.py results\某次运行 --fps 15
```

在 `config.py` 设置 `STATS_START`（单位为 t*）：`None` 默认从 `t_end/2` 开始，例如 `t_end=200` 时从 100 开始；也可指定 `STATS_START=150.0`。统计自动排除第 0 步力占位值及不在常规采样间隔上的末步，并在表中标出实际使用区间。默认取后半段不代表已达到稳定脱涡。

RMS 沿用原版的**脉动均方根**定义：`C_rms = sqrt(mean((C-mean(C))**2))`。表中第一列为 `mean(Cd)`；CSV/JSON 同时保留 `Cd_rms_total`、`Cl_rms_total`，即原信号 `sqrt(mean(C**2))`，以区分两种 RMS。

St 由升力去线性趋势、加 Hann 窗后的 FFT 主峰估计，再用向上过零周期交叉检查。由于时间轴是 `t*=tU/D`，其频率直接等于 `St=fD/U`，无需再次乘 `D/U`。至少要求 32 个样本、3 个完整周期、每周期 8 个采样点，且升力脉动超过 1e-6；不满足或未找到一致主频时显示 `N/A`，不会输出伪造的 0。上述阈值是程序的基本可辨识性检查，不是物理验证标准。即便得到 St，也只是所选时间窗的频率估计；两半窗变化较大时 JSON/终端会提示。

已有结果可只补算表格，无需运行求解器或重绘流场：

```powershell
python force_stats.py results\某次运行 --start 100
```

独立 `force_stats.py` 不传 `--start` 时使用该历史时序结束时间的一半；`postprocess.py` 优先采用 `final_state.npz` 保存的统计起点，旧文件没有该参数时使用时序后半段。FFT 实现参考 [NumPy 实数 FFT 文档](https://numpy.org/doc/stable/reference/generated/numpy.fft.rfft.html)，窗与去趋势的频谱估计含义参见 [SciPy periodogram 文档](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.periodogram.html)；本模块只依赖 NumPy 与 Matplotlib。

为集中展示计算流程，简化版省去了求解器命令行解析、配置类、续算、网格批量扫描和严格统计收敛判定；这些功能仍可在原目录使用。最终状态文件不是原版的续算检查点。本目录不自动给出网格收敛或统计稳定的结论。

回归检查需要原环境中的 Numba，并读取旁边原求解器作对照：

```powershell
..\cylinder_uniform_20261012\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
```

检查覆盖同条件下的流场、升阻力、外边界和结果保存；这不代替长时间稳定性及物理验证。
