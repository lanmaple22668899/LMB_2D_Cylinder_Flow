# -*- coding: utf-8 -*-
"""D2Q9–BGK 求解器：几何、初始化、碰撞迁移、边界和升阻力。"""
import numpy as np

# D2Q9：静止、北、东北、东、东南、南、西南、西、西北。
cxs = np.array([0, 0, 1, 1, 1, 0, -1, -1, -1])
cys = np.array([0, 1, 1, 0, -1, -1, -1, 0, 1])
weights = np.array([4/9, 1/9, 1/36, 1/9, 1/36, 1/9, 1/36, 1/9, 1/36])
opposite = np.array([0, 5, 6, 7, 8, 1, 2, 3, 4])


def macroscopic(F):
    """由九个方向的分布函数求密度、x 速度、y 速度。"""
    rho = np.sum(F, axis=-1)
    ux = np.sum(F*cxs, axis=-1)/rho
    uy = np.sum(F*cys, axis=-1)/rho
    return rho, ux, uy


def equilibrium(rho, ux, uy):
    """逐方向计算平衡分布，写法与参考代码的 Feq 循环相同。"""
    Feq = np.empty(rho.shape + (9,))
    for i, cx, cy, w in zip(range(9), cxs, cys, weights):
        cu = cx*ux + cy*uy
        Feq[..., i] = rho*w*(1 + 3*cu + 4.5*cu*cu - 1.5*(ux*ux + uy*uy))
    return Feq


def set_boundary(F, boundary, neighbor, rho, ux, uy):
    """边界分布 = 边界平衡分布 + 内邻点的非平衡分布。

    boundary/neighbor 是 (y索引, x索引)；slice(None) 表示整行或整列。
    """
    ri, ui, vi = macroscopic(F[neighbor])
    F[boundary] = equilibrium(rho, ux, uy) + F[neighbor] - equilibrium(ri, ui, vi)

def solve(N, Re, U, t_end, sample_dt, perturbation, frame_dt=1.0, on_frame=None,
          *, Lx_D=10.0, Ly_D=5.0):
    """返回最终分布、力时序、圆柱掩膜；on_frame(F, step, solid) 可读取快照。"""
    if not all(np.isfinite([N, Re, U, t_end, sample_dt, perturbation, Lx_D, Ly_D])):
        raise ValueError('参数必须为有限数值。')
    if not isinstance(N, (int, np.integer)) or N < 8 or N % 2:
        raise ValueError('N 必须为不小于 8 的偶整数。')
    if (Re <= 0 or not 0 < U <= 0.08 or min(t_end, sample_dt) <= 0
            or not 0 <= perturbation <= 0.1):
        raise ValueError('检查 Re、U、时间参数和扰动幅值。')
    if on_frame is not None and (not np.isfinite(frame_dt) or frame_dt <= 0):
        raise ValueError('动画帧间隔必须为正数。')
    if min(Lx_D, Ly_D) <= 0:
        raise ValueError('Lx_D、Ly_D 必须为正数，表示圆柱直径的倍数。')
    # N 只控制每个直径的分辨率；两方向使用相同网格间距 D/N。
    Nx = int(np.floor(Lx_D*N + 0.5)) + 1
    Ny = int(np.floor(Ly_D*N + 0.5)) + 1
    xc, yc, radius = (Nx-1)/4, (Ny-1)/2, 0.5*N
    # 圆心位于域长的 1/4、域高的 1/2；圆面与外边界至少相隔两个格距，
    # 为 Bouzidi 插值和外边界的内邻点重构留出流体节点。
    if min(xc-radius, yc-radius, Nx-1-xc-radius, Ny-1-yc-radius) < 2:
        raise ValueError('流体域太小：圆柱表面与各外边界至少需要相隔两个网格间距。')
    tau = 0.5 + 3*U*N/Re     # nu = U*N/Re，tau = 0.5 + 3*nu
    Nt = int(np.ceil(t_end*N/U))
    # print(Nt)
    sample_steps = max(1, round(sample_dt*N/U))
    if tau <= 0.505:
        print('提示：tau 接近 0.5，应加密网格或降低 Re 并检查稳定性。')
    # 2. 几何：域尺寸来自配置，圆心跟随实际域尺寸，半径 0.5D。
    X, Y = np.meshgrid(np.arange(Nx), np.arange(Ny))
    cylinder = (X-xc)**2 + (Y-yc)**2 <= radius**2
    inner = (~cylinder).copy()
    inner[[0, -1], :] = False
    inner[:, [0, -1]] = False

    # 找到从流体指向圆柱的连线，求真实圆面交点 q。
    # q 不是统一取 0.5；这样保留原版的 Bouzidi 曲面边界精度。
    wall_x, wall_y, wall_k, wall_q = [], [], [], []
    for k in range(1, 9):
        y, x = np.nonzero(inner)
        hit = cylinder[y+cys[k], x+cxs[k]]
        x, y = x[hit], y[hit]
        a = float(cxs[k]**2 + cys[k]**2)
        b = (x-xc)*cxs[k] + (y-yc)*cys[k]
        c = (x-xc)**2 + (y-yc)**2 - radius**2
        # 把连线 (x+q*cx,y+q*cy) 代入圆方程：a*q²+2*b*q+c=0。
        q = (-b-np.sqrt(np.maximum(b*b-a*c, 0)))/a
        if np.any(q <= 0) or np.any(q > 1+1e-12):
            raise ValueError('圆柱交点 q 超出有效范围。')
        if np.any(cylinder[y-cys[k], x-cxs[k]] & (q < 0.5)):
            raise ValueError('Bouzidi 插值缺少第二个流体点。')
        wall_x.extend(x)
        wall_y.extend(y)
        wall_k.extend([k]*len(x))
        wall_q.extend(np.minimum(q, 1))
    x = np.asarray(wall_x)
    y = np.asarray(wall_y)
    k = np.asarray(wall_k)
    q = np.asarray(wall_q)
    cx, cy, inv = cxs[k], cys[k], opposite[k]

    # 3. 初始条件：均匀来流，只在尾流中加确定性的局部微扰。
    rho = np.ones((Ny, Nx))
    ux = np.full((Ny, Nx), U)
    uy = perturbation*U*np.exp(-((X/N-xc/N-1.0)/0.5)**2-((Y/N-yc/N)/0.4)**2)
    uy[[0, -1], :] = 0
    uy[:, [0, -1]] = 0
    ux[cylinder] = 0
    uy[cylinder] = 0
    F = equilibrium(rho, ux, uy)  # F[y,x,k] 与参考代码的数组形状相同
    rho, ux, uy = macroscopic(F[~cylinder])
    history = [[0, 0, 0, 0, rho.mean(), rho.min(), rho.max(),
                np.hypot(ux, uy).max()*np.sqrt(3)]]  # 第 0 行的力只是占位值
    force_scale = 0.5*U**2*N    # 参考密度 rho0 = 1
    print(f'grid={Nx}x{Ny}, tau={tau:g}, steps={Nt}', flush=True)
    print(f'domain={(Nx-1)/N:g}D x {(Ny-1)/N:g}D, dx=D/{N}', flush=True)
    print(f'cylinder center=({xc/N:g}D, {yc/N:g}D)', flush=True)

    # 可选回调只读取流场；绘图和保存全部由外部模块负责。
    if on_frame is not None:
        frame_steps = max(1, round(frame_dt*N/U))
        on_frame(F, 0, cylinder)

    # 4. 时间推进：碰撞 → 迁移 → 圆柱反弹/测力 → 外边界。
    for it in range(1, Nt+1):
        rho, ux, uy = macroscopic(F)
        Feq = equilibrium(rho, ux, uy)
        Fpost = F - (F-Feq)/tau
        Fpost[cylinder] = F[cylinder]  # 固体内部不参与流体碰撞

        # 非周期迁移：切片只拉取内部格点，外边界稍后单独重构。
        Fnew = F.copy()
        for i, ci, cj in zip(range(9), cxs, cys):
            Fnew[1:-1, 1:-1, i] = Fpost[1-cj:Ny-1-cj, 1-ci:Nx-1-ci, i]
        Fnew[cylinder] = F[cylinder]

        # Bouzidi 反弹：q<0.5 借用背后流体点，q>=0.5 借用本点反方向。
        outgoing = Fpost[y, x, k]
        incoming = np.where(q < 0.5,
            2*q*outgoing + (1-2*q)*Fpost[y-cy, x-cx, k],
            outgoing/(2*q) + (2*q-1)/(2*q)*Fpost[y, x, inv])
        Fnew[y, x, inv] = incoming
        Fx = np.sum((outgoing+incoming)*cx)
        Fy = np.sum((outgoing+incoming)*cy)

        # 上下开放侧边界：密度、速度取内邻点；允许 uy 非零。
        for boundary_y, neighbor_y in ((0, 1), (-1, -2)):
            rho_b, ux_b, uy_b = macroscopic(Fnew[neighbor_y, 1:-1])
            set_boundary(Fnew, (boundary_y, slice(1, -1)),
                         (neighbor_y, slice(1, -1)), rho_b, ux_b, uy_b)
        # 入口：ux=U、uy=0，密度取新时刻内邻点。
        rho_b, _, _ = macroscopic(Fnew[:, 1])
        set_boundary(Fnew, (slice(None), 0), (slice(None), 1),
                     rho_b, np.full(Ny, U), np.zeros(Ny))
        # 出口：用旧时刻出口/内邻点，将密度和速度一起作迎风对流。
        r0, u0, v0 = macroscopic(F[:, -1])
        ri, ui, vi = macroscopic(F[:, -2])
        set_boundary(Fnew, (slice(None), -1), (slice(None), -2),
                     (1-U)*r0+U*ri, (1-U)*u0+U*ui, (1-U)*v0+U*vi)
        F = Fnew             # 四角已经由入口/出口处理

        if on_frame is not None and (it % frame_steps == 0 or it == Nt):
            on_frame(F, it, cylinder)

        if it % sample_steps == 0 or it == Nt:
            rho, ux, uy = macroscopic(F[~cylinder])
            mach = np.hypot(ux, uy)*np.sqrt(3)
            if (not np.isfinite(F).all() or not np.isfinite(mach).all()
                    or rho.min() < 0.5 or rho.max() > 1.5 or mach.max() > 0.5):
                raise FloatingPointError(f'第 {it} 步密度或速度异常，请调整参数。')
            history.append([it, it*U/N, Fx/force_scale, Fy/force_scale,
                            rho.mean(), rho.min(), rho.max(), mach.max()])
            if it % (100*sample_steps) == 0 or it == Nt:
                print(f't*={it*U/N:.3f}, Cd={Fx/force_scale:.6f}, Cl={Fy/force_scale:.6f}', flush=True)

    return F, np.asarray(history), cylinder
