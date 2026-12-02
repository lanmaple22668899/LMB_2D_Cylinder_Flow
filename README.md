# LMB_2D_Cylinder_Flow · PyTorch

二维圆柱绕流的 PyTorch 格子玻尔兹曼求解器，支持 CPU、CUDA Graph 正向求解、断点续算及可微黏度反演。NumPy 版本见 [main 分支](https://github.com/lanmaple22668899/LMB_2D_Cylinder_Flow/tree/main)。

`original/` 保存运行和回归测试使用的 NumPy 源码快照。`source_manifest.json` 记录快照的 SHA256，入口在运行前后校验这些文件。`unchanged_source_files` / `unchanged_files` 表示通过校验的快照文件数。如需对照独立保留的历史源码，可将其放在同级 `cylinder_uniform_20261012_simple` 目录，然后调用 `run_experiment.verify_sources(check_external=True)`。

## 日常计算：改哪个文件、运行哪个文件

1. 修改**本目录的 `config.py`**，集中设置 `N`、`Re`、`U`、`Lx_D`、`Ly_D`、`t_end` 等参数。
2. 运行**本目录的 `cylinder_torch.py`**，默认读取上述配置并输出到新的 `results/时间戳_forward/`。
3. `original/config.py` 是原始快照，不要修改。`run_experiment.py` 专门用于性能和黏度反演实验，参数通过其命令行设置。

```powershell
python -B cylinder_torch.py
```

命令行参数覆盖 `config.py`，例如 `--t-end 2` 做短试算。`DEVICE='auto'` 自动选择 CUDA/CPU，`USE_CUDA_GRAPH=True` 启用 CUDA 正向加速；可用 `--eager`/`--graph` 临时切换。续算的几何、物性、精度和采样节奏以断点为准。

## 与原算例一致的输出

`config.py` 默认 `SAVE_GIF=True`，因此直接运行 `cylinder_torch.py`，计算结束后自动生成：

| 文件 | 内容 |
|---|---|
| `flow.gif` | 真实求解快照的速度与涡量动画，保持全程固定色标 |
| `flow.png` | 最终速度/涡量云图 |
| `coefficients.png`、`history.csv` | 升阻力系数时序及密度/Mach 诊断 |
| `coefficients_window.png` | 统计窗口的升阻力曲线，避免启动大峰值压缩后期脉动的显示 |
| `force_statistics.png` / `.csv` / `.json` | 平均阻力、阻力/升力脉动 RMS、斯托哈尔数 St 及频率检查说明 |
| `animation_frames.npz` | 原始动画场、准确格子步数与模拟时刻，可独立重绘 |
| `final_state.npz`、`fields.npz`、`checkpoint.npz` | 最终分布、后处理数值场和续算断点 |

`GIF_DT` 控制模拟时间的帧间隔，`GIF_FPS` 控制播放帧率，二者互不改变求解物理过程。GIF 播放间隔取整为 10 ms，实际间隔保存在 `run_summary.json`。`SAVE_GIF=False` 关闭动画；此时 `SAVE_SNAPSHOTS=True` 仍可仅保存原始快照。两个开关都为 False 时不采集动画场。命令行对应 `--gif` / `--no-gif`、`--gif-dt`（也支持原 `--snapshot-dt`）、`--gif-fps`。关闭 GIF 后，可用 `--snapshots` / `--no-snapshots` 单独控制快照。

St 通过升力去趋势加窗 FFT 和过零周期交叉检查估计。当前默认 `t_end=300.0`、`STATS_START=None`，取后半段 `t*=150~300`，与 NumPy 对照结果的时间窗一致。修改计算终点会同时改变默认统计起点；也可显式指定 `STATS_START`。若样本太少、波动过小或没有一致脱涡周期，输出 `St=N/A`（JSON 为 `null`）并保留原因；延长计算也不保证必然通过。统计值不是网格/计算域收敛证明。

已有快照可独立生成 GIF，已有时序可独立重算统计：

```powershell
python -B make_gif.py results\某目录 --fps 15
python -B force_stats.py results\某目录 --start 100
```

## 保留的数值模型

- 原方向编号、channel-last `F[y,x,k]`、D2Q9-BGK。
- 圆柱解析交点 Bouzidi 插值反弹，保留 q<0.5 / q>=0.5 两分支及原动量交换测力。
- 非周期迁移；上下开放侧边界；均匀速度入口；密度和速度一起对流更新的出口；角点顺序不变。
- 初始尾流使用确定性微扰。性能与反演实验的默认计算域为 15D × 8D，圆心为 (3.75D, 4D)。
- 日常正向默认配置采用 50D × 25D 的计算域、N=16、Re=100、U=0.03、t*=300，统计窗为 t*=150～300。
- 没有改成周期通道、直壁反弹或体力驱动模型。

## 文件

| 文件 | 职责 |
|---|---|
| `config.py` | 日常正向计算的集中参数，带中文说明；供 `cylinder_torch.py` 读取 |
| `torch_solver.py` | 可微 PyTorch 核心，所有状态更新均为非原位运算，支持对黏度/松弛时间求导 |
| `numpy_reference.py` | 用 AST 从快照提取原数值循环；不改公式，排除 I/O/几何设置以公平计时 |
| `cuda_graph.py` | 固定几何/参数的 CUDA Graph 正向执行；**不可用于本项目的反向传播** |
| `cylinder_torch.py` | 实际圆柱正向求解、续算与诊断；保留快照的测力统计口径 |
| `checkpoints.py` | 完整分布函数与力历史的原子断点保存、校验和恢复；不用 pickle |
| `postprocess.py` / `plot_layout.py` | 本副本的后处理；跨固体差分的近壁涡量置为 NaN，坐标统一为 x/D、y/D |
| `make_gif.py` | 真实快照转 GIF，支持独立重绘 |
| `force_stats.py` | 升阻力和 St 的独立统计入口，复用原快照中已核验的方法 |
| `run_experiment.py` | 同条件性能测量、梯度检查、黏度反演与无导数对照 |
| `test_torch_solver.py` | 原版回归、边界/测力一致、有限差分梯度、checkpoint 与 CUDA Graph 测试 |
| `plot_results.py` | 仅从真实 JSON/NPZ 绘图 |
| `run_reynolds_sweep_300_800.py` | 串行运行 Re=300～800 的 CUDA 扫描 |
| `test_workflow.py` | CPU/CUDA Graph 续算一致性、无效输入、近壁差分模板与结果文件检查 |
| `requirements.txt` / `requirements-lock.txt` | 通用依赖及 CUDA 实验环境的版本记录 |

## 安装与快速试算

在仓库根目录使用 Python 3.12 创建环境。PowerShell 示例：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -B cylinder_torch.py --device cpu --N 8 --Lx-D 10 --Ly-D 5 --t-end 0.1 --no-gif
```

Linux 可用 `source .venv/bin/activate` 激活环境。使用兼容 CUDA 12.8 的 NVIDIA 环境时，可在独立虚拟环境中把 PyTorch 安装命令换成：

```powershell
python -m pip install torch==2.11.0+cu128 --index-url https://download.pytorch.org/whl/cu128
```

`requirements-lock.txt` 记录原 CUDA 实验环境的具体版本。安装测试依赖后可运行：

```powershell
python -m pip install pytest==9.1.1
python -B -m pytest -q
```

## 正向求解与实验示例

```powershell
# 普通 CPU、CUDA eager、CUDA Graph；FP64 与 FP32 分列
python -B run_experiment.py benchmark --resolutions 16 32 64 --steps 50 --repeats 3

# 按 config.py 运行完整正向计算；CUDA 环境默认使用 CUDA Graph 与 FP64
python -B cylinder_torch.py --snapshots
# 小规模试算
python -B cylinder_torch.py --t-end 2
# 不使用 CUDA Graph
python -B cylinder_torch.py --eager --t-end 2

# 自定义域/入口速度与输出采样；自动派生圆心、网格和实际采样步数
python -B cylinder_torch.py --N 16 --Re 100 --U 0.03 --Lx-D 20 --Ly-D 10 --t-end 20 --sample-dt 0.05 --snapshots

# 每 10 个 t* 保存断点，正常结束时也保存；0 只关闭周期保存
python -B cylinder_torch.py --t-end 20 --checkpoint-dt 10
# 将下方路径换成真实 checkpoint.npz。t-end 是累计终止时刻，不是新增时长。
python -B cylinder_torch.py --resume results\某目录\checkpoint.npz --t-end 40 --snapshots

# CPU 双精度短时间窗反演（不是全长150时间单位反演）
python -B run_experiment.py inverse --device cpu --N 16
# 可选 GPU 与 checkpoint，不代表必然更快
python -B run_experiment.py inverse --device cuda --N 16 --checkpoint 8
# 可修改合成真值 Re、初猜及黏度搜索范围，初猜必须在边界内
python -B run_experiment.py inverse --Re 100 --initial-re 60 --nu-factor 8

# 对已有结果绘图，将路径替换成实际输出
python -B plot_results.py results\某目录\benchmark.json results\另一目录\inverse.json
```

所有运行默认创建新的时间戳结果目录，指定 `--output` 时也拒绝覆盖已存在目录。`original/cylinder_lbm.py` 是保存的旧入口，不是 PyTorch 入口。

恢复计算继承断点的几何、Re、入口速度、精度和采样节奏；显式传入冲突参数会报错。可切换 CPU/CUDA，跨设备结果只保证浮点容差内一致。同一设备和后端的分段/连续计算在回归测试中逐元素比较。恢复后保留完整力历史，去掉旧终点的非整间隔采样，避免破坏 FFT 的等间隔前提。快照与诊断序列仅覆盖本次执行段；需要此前动画时保留此前输出目录。

每次输出包含 `checkpoint.npz`、`final_state.npz`、`history.csv`、`fields.npz` 和 `run_summary.json`。`diagnostics.json` 记录流体节点分布函数总和及相对初值的质量变化；本算例边界开放，这不是封闭系统的质量守恒误差。断点是 NPZ 数组加 JSON 元数据，只恢复正向状态；反演 `--checkpoint` 是激活重算，二者不同。

`fields.npz` 保存无量纲坐标 `x_D`/`y_D` 及 `vorticity_valid` 掩码，不再假定圆柱直径为 40 mm。固体及跨固体差分的涡量是 NaN，不代表这些地方涡量为零，也不构成壁面涡量估计。静态图与快照共用这一处理。

独立重新生成本副本的静态图：

```powershell
python -B postprocess.py results\某目录
```

`run_reynolds_sweep_300_800.py` 是历史批处理入口。运行前需把 `config.py` 设置为 N=32、Re=300、t*=300、FP64、启用 CUDA Graph 和 GIF，并使用新算例。扫描会依次更新配置中的 Re，最后保留最近写入的 Re。

## 性能测量含义

- NumPy 基准直接抽取原代码的数学运算，不换成另一种物理边界；测试与完整原 `solve()` 的分布/测力一致。
- 测量每步完整碰撞、迁移、Bouzidi、测力及外边界；所有后端均排除初始化、绘图、磁盘输出、诊断。
- GPU 预热并在计时边界同步；从相同初始态重复，保存每次原始耗时，报告中位数。
- CPU Torch 使用一个计算线程；NumPy本算例主要为数组操作。硬件功率、其他桌面GPU应用等会影响结果。
- FP64 对 FP64 才是同精度比较；FP32 只能作为近似精度方案，单独报告相对误差。
- Graph capture/初始化开销单列，不计入稳定态推进吞吐；短作业需把设置成本考虑进去。
- MLUPS 以全部网格节点计数，包含固体节点。
- 这些基准不是与手工优化 CUDA、Numba 或生产 CFD 库的比较。

## 反演实验的严格范围

使用**原 NumPy 离散求解器**生成无噪声合成观测。默认从真实参数推进300步后的完整分布函数作为**所有候选参数共有的已知初始状态**，再观测24步短时间窗内每8步的局部速度。

反演额外保存 `observations.npz`：全部观测时刻、区域掩码、目标与预测的 ROI 速度，以及 U 和损失缩放系数。可用 `mean(((predicted_roi-target_roi)/U)**2)*loss_scale` 独立复算最终损失。`gradient_checks.json` 保留中心差分检查；`inverse.json` 中 `validation` 分别标明梯度、优化器、参数恢复和场变量检查。若优化未通过验收，先保存结果再以非零退出码结束，便于排查；不会把未收敛结果标成成功。

观测区域是圆心 x/D 前0.8至后2、y/D 上下1以内的流体点。优化变量是 `theta=log(nu)`，因此 `tau=0.5+3*exp(theta)>0.5`；还设置黏度上下界，不宣称这构成稳定性证明。默认真实 Re=200，初始猜测 Re=80，固定 U、N 和格子时刻，不因改变黏度而更改 dt 或观察时刻。

损失为 `1e4 * mean(((u_pred-u_target)/U)^2)`。优化使用 L-BFGS-B 和真实反向自动微分；中心有限差分检查同一损失的梯度。另以相同求解器/精度/观测/参数范围运行有界一维无导数优化，比较总时间，避免预设“自动微分一定更快”。绘图横轴为目标函数评估次数，不冒称优化迭代次数。

**这是条件化的短时间窗、同离散模型的参数恢复测试**。它假设已知完整初始分布，不等于实际实验仅有速度传感器的辨识问题；没有噪声、没有辨识多个参数、没有独立物理真值。它验证实现和优化可行性，不能证明真实黏度精度、可辨识性或圆柱绕流的网格收敛。

## 已知限制

- 固定布尔几何不可直接用于圆柱半径/形状梯度。
- 长时间直接展开反向传播需要大量内存，可使用 checkpoint（以重算换内存）。
- CUDA Graph 实现只用于正向加速，不把它的速度冒充可微求解器速度。
- 长时非定常解对精度扰动敏感；短时 FP32 一致性不能保证长期相位或统计相同。
- 完整正向运行产生的 St 和力统计沿用原程序；它们不是网格收敛/远场无界圆柱基准验证。
