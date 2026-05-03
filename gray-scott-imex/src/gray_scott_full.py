"""
Gray-Scott 反应扩散系统 - 完整科研级代码
包含：
  1. IMEX Crank-Nicolson 求解器（主模拟）
  2. 收敛阶验证实验（支柱③）
  3. (F,k) 参数相图扫描（支柱③）
  4. 性能对比：显式Euler vs IMEX（支柱④）

依赖：numpy, scipy, matplotlib
安装：pip install numpy scipy matplotlib
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.sparse import eye, kron, diags
from scipy.sparse.linalg import splu
import time

# ============================================================
# 1. 工具函数：构造二维周期Laplacian矩阵
# ============================================================

def build_laplacian_1d(N, dx):
    """
    构造一维周期边界条件下的差分Laplacian矩阵
    数学对应：(u_{i-1} - 2u_i + u_{i+1}) / dx^2
    周期边界：u_{-1} = u_{N-1}, u_{N} = u_0
    """
    diag_main  = -2.0 * np.ones(N)
    diag_off   =  1.0 * np.ones(N - 1)
    A = diags([diag_off, diag_main, diag_off], [-1, 0, 1], format='lil')
    # 周期边界角元素
    A[0, N-1] = 1.0
    A[N-1, 0] = 1.0
    return A.tocsr() / dx**2


def build_laplacian_2d(N, dx):
    """
    二维Laplacian = I⊗A + A⊗I  (Kronecker积)
    数学对应：∇²u ≈ (u_{i-1,j}+u_{i+1,j}+u_{i,j-1}+u_{i,j+1}-4u_{i,j})/dx²
    """
    A  = build_laplacian_1d(N, dx)
    I  = eye(N, format='csr')
    L2 = kron(I, A) + kron(A, I)
    return L2


# ============================================================
# 2. 核心求解器：IMEX Crank-Nicolson
# ============================================================

def build_imex_solver(N, dx, dt, Du, Dv):
    """
    预构造IMEX隐式矩阵并做LU分解（循环外只做一次）

    IMEX格式：
      扩散项 → Crank-Nicolson隐式（无条件稳定）
      反应项 → 显式（避免非线性方程组）

    线性系统：
      (I - dt/2 * Du * L) u^{n+1} = (I + dt/2 * Du * L) u^n + dt * f(u^n, v^n)
    """
    L  = build_laplacian_2d(N, dx)
    I  = eye(N*N, format='csr')

    Au = I - 0.5 * dt * Du * L   # u的隐式矩阵
    Av = I - 0.5 * dt * Dv * L   # v的隐式矩阵

    Eu = I + 0.5 * dt * Du * L   # u的显式扩散部分
    Ev = I + 0.5 * dt * Dv * L   # v的显式扩散部分

    # LU预分解：只做一次，每步直接用
    lu_u = splu(Au.tocsc())
    lu_v = splu(Av.tocsc())

    return lu_u, lu_v, Eu, Ev, L


def reaction_f(u, v, F):
    """u的反应项：-uv² + F(1-u)"""
    return -u * v**2 + F * (1.0 - u)


def reaction_g(u, v, F, k):
    """v的反应项：uv² - (F+k)v"""
    return u * v**2 - (F + k) * v


def run_simulation(N=128, F=0.040, k=0.060, Du=0.16, Dv=0.08,
                   dt=1.0, T=2000, seed=42):
    """
    主模拟函数
    返回最终状态 (u, v)，形状均为 (N, N)
    """
    dx = 1.0 / N
    rng = np.random.default_rng(seed)

    # 初始化：均匀稳态 + 中心小扰动
    u = np.ones((N, N))
    v = np.zeros((N, N))
    cx, cy = N//2, N//2
    r = N // 10
    u[cx-r:cx+r, cy-r:cy+r] = 0.5 + 0.1 * rng.random((2*r, 2*r))
    v[cx-r:cx+r, cy-r:cy+r] = 0.25 + 0.1 * rng.random((2*r, 2*r))

    lu_u, lu_v, Eu, Ev, _ = build_imex_solver(N, dx, dt, Du, Dv)

    n_steps = int(T / dt)
    for _ in range(n_steps):
        u_flat = u.ravel()
        v_flat = v.ravel()

        f = reaction_f(u_flat, v_flat, F)
        g = reaction_g(u_flat, v_flat, F, k)

        rhs_u = Eu @ u_flat + dt * f
        rhs_v = Ev @ v_flat + dt * g

        u_flat = lu_u.solve(rhs_u)
        v_flat = lu_v.solve(rhs_v)

        u = u_flat.reshape(N, N)
        v = v_flat.reshape(N, N)

    return u, v


# ============================================================
# 3. 支柱③：收敛阶验证
# ============================================================

def convergence_test(N=64, F=0.040, k=0.060, Du=0.16, Dv=0.08, T=10):
    """
    时间收敛阶验证
    理论：IMEX CN格式时间方向二阶 → 误差 ~ C·Δt²
    方法：以极小步长dt_ref为"精确解"，比较粗步长误差
    """
    print("=" * 55)
    print("收敛阶验证实验（时间方向，IMEX Crank-Nicolson）")
    print("=" * 55)

    dt_ref = 0.01   # 参考解步长（充分小）
    dts    = [1.0, 0.5, 0.25, 0.125]

    print(f"参考解步长: dt_ref = {dt_ref},  T = {T}")
    print(f"测试步长:   {dts}\n")

    # 计算参考解
    u_ref, v_ref = run_simulation(N=N, F=F, k=k, Du=Du, Dv=Dv,
                                   dt=dt_ref, T=T, seed=0)

    errors = []
    for dt in dts:
        u, v = run_simulation(N=N, F=F, k=k, Du=Du, Dv=Dv,
                               dt=dt, T=T, seed=0)
        err = np.sqrt(np.mean((u - u_ref)**2))
        errors.append(err)
        print(f"  dt = {dt:.3f}  |  ||e||₂ = {err:.3e}")

    print("\n  收敛阶 p:")
    orders = []
    for i in range(len(errors) - 1):
        p = np.log(errors[i] / errors[i+1]) / np.log(dts[i] / dts[i+1])
        orders.append(p)
        print(f"  dt {dts[i]:.3f} → {dts[i+1]:.3f}  |  p = {p:.3f}")

    print(f"\n  平均收敛阶: {np.mean(orders):.3f}  （理论值 ≈ 2.00）")

    # 画log-log收敛图
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.loglog(dts, errors, 'o-', color='#185FA5', lw=2,
              markersize=7, label='IMEX CN 误差')
    # 参考斜率线
    ref_line = errors[0] * (np.array(dts) / dts[0])**2
    ax.loglog(dts, ref_line, '--', color='#888780', lw=1.2, label='slope = 2（理论）')
    ax.set_xlabel('时间步长 Δt', fontsize=12)
    ax.set_ylabel('均方根误差 $||e||_2$', fontsize=12)
    ax.set_title('收敛阶验证：IMEX Crank-Nicolson', fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(True, which='both', alpha=0.3)
    plt.tight_layout()
    plt.savefig('convergence_test.png', dpi=150)
    print("\n  收敛图已保存：convergence_test.png")
    plt.show()

    return dts, errors, orders


# ============================================================
# 4. 支柱③：(F,k) 参数相图扫描
# ============================================================

PATTERN_PARAMS = {
    # 名称          F       k
    'spots':     (0.035, 0.065),
    'stripes':   (0.025, 0.055),
    'maze':      (0.040, 0.060),
    'worms':     (0.030, 0.057),
    'holes':     (0.039, 0.058),
    'chaos':     (0.026, 0.051),
}


def phase_diagram_scan(n_F=8, n_k=8, T=1500, N=64):
    """
    扫描 (F,k) 参数空间，记录每组参数下v的空间标准差
    高std → 斑图明显；低std → 均匀稳态

    Pearson (1993) 参考区域：
      spots:   F∈[0.03,0.04], k∈[0.06,0.07]
      stripes: F∈[0.02,0.03], k∈[0.05,0.06]
    """
    print("=" * 55)
    print(f"(F,k) 参数相图扫描  [{n_F}×{n_k} 网格, T={T}]")
    print("=" * 55)

    F_vals = np.linspace(0.020, 0.055, n_F)
    k_vals = np.linspace(0.045, 0.075, n_k)
    std_map = np.zeros((n_k, n_F))

    total = n_F * n_k
    count = 0
    for i, k in enumerate(k_vals):
        for j, F in enumerate(F_vals):
            u, v = run_simulation(N=N, F=F, k=k, T=T, dt=1.0, seed=1)
            std_map[i, j] = np.std(v)
            count += 1
            print(f"  [{count:3d}/{total}] F={F:.3f}, k={k:.3f}  "
                  f"→ std(v) = {std_map[i,j]:.4f}")

    # 绘制相图
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(std_map, origin='lower', aspect='auto',
                   extent=[F_vals[0], F_vals[-1], k_vals[0], k_vals[-1]],
                   cmap='plasma')
    plt.colorbar(im, ax=ax, label='std(v)  [斑图强度]')
    ax.set_xlabel('进料率 F', fontsize=12)
    ax.set_ylabel('消耗率 k', fontsize=12)
    ax.set_title('Gray-Scott (F,k) 参数相图', fontsize=13)

    # 标注Pearson文献中的典型区域
    ax.annotate('spots\n(Pearson 1993)', xy=(0.037, 0.065),
                fontsize=9, color='white',
                bbox=dict(boxstyle='round,pad=0.2', fc='#185FA5', alpha=0.7))
    ax.annotate('stripes\n(Pearson 1993)', xy=(0.024, 0.053),
                fontsize=9, color='white',
                bbox=dict(boxstyle='round,pad=0.2', fc='#0F6E56', alpha=0.7))

    plt.tight_layout()
    plt.savefig('phase_diagram.png', dpi=150)
    print("\n  相图已保存：phase_diagram.png")
    plt.show()

    return F_vals, k_vals, std_map


# ============================================================
# 5. 支柱④：性能对比（显式Euler vs IMEX）
# ============================================================

def run_explicit_euler(N=64, F=0.040, k=0.060, Du=0.16, Dv=0.08,
                        dt=0.5, T=100, seed=42):
    """显式Euler（对照组，受CFL限制）"""
    dx = 1.0 / N
    rng = np.random.default_rng(seed)

    u = np.ones((N, N))
    v = np.zeros((N, N))
    cx, cy = N//2, N//2
    r = N // 10
    u[cx-r:cx+r, cy-r:cy+r] = 0.5 + 0.1 * rng.random((2*r, 2*r))
    v[cx-r:cx+r, cy-r:cy+r] = 0.25 + 0.1 * rng.random((2*r, 2*r))

    def laplacian_explicit(w):
        return (np.roll(w,1,0)+np.roll(w,-1,0)+
                np.roll(w,1,1)+np.roll(w,-1,1)-4*w) / dx**2

    n_steps = int(T / dt)
    for _ in range(n_steps):
        Lu = laplacian_explicit(u)
        Lv = laplacian_explicit(v)
        f  = reaction_f(u, v, F)
        g  = reaction_g(u, v, F, k)
        u  = u + dt * (Du * Lu + f)
        v  = v + dt * (Dv * Lv + g)

    return u, v


def performance_comparison(N=64, T=200):
    """
    对比显式Euler（小步长）vs IMEX CN（大步长）的计算耗时
    """
    print("=" * 55)
    print("性能对比：显式Euler vs IMEX Crank-Nicolson")
    print("=" * 55)

    # CFL条件下显式Euler最大步长
    dx   = 1.0 / N
    Du   = 0.16
    dt_explicit = 0.4 * dx**2 / Du   # CFL安全系数0.4
    dt_imex     = 1.0                 # IMEX无条件稳定，用大步长

    print(f"网格: {N}×{N},  T={T}")
    print(f"显式Euler 步长: dt = {dt_explicit:.4f}  "
          f"(CFL限制, {int(T/dt_explicit)} 步)")
    print(f"IMEX CN   步长: dt = {dt_imex:.1f}      "
          f"(无CFL限制, {int(T/dt_imex)} 步)\n")

    # 计时：显式
    t0 = time.perf_counter()
    run_explicit_euler(N=N, dt=dt_explicit, T=T, seed=0)
    t_explicit = time.perf_counter() - t0

    # 计时：IMEX
    t0 = time.perf_counter()
    run_simulation(N=N, dt=dt_imex, T=T, seed=0)
    t_imex = time.perf_counter() - t0

    speedup = t_explicit / t_imex
    dt_ratio = dt_imex / dt_explicit

    print(f"  显式Euler 耗时: {t_explicit:.2f} s")
    print(f"  IMEX CN   耗时: {t_imex:.2f} s")
    print(f"  步长倍数:       {dt_ratio:.1f}×")
    print(f"  实测加速比:     {speedup:.1f}×")

    # 可视化对比结果（选几个典型pattern）
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    fig.suptitle('Gray-Scott Turing 斑图：不同(F,k)参数', fontsize=14)

    patterns = [
        ('spots',   0.035, 0.065),
        ('stripes', 0.025, 0.055),
        ('maze',    0.040, 0.060),
        ('worms',   0.030, 0.057),
        ('holes',   0.039, 0.058),
        ('chaos',   0.026, 0.051),
    ]
    for ax, (name, F, k) in zip(axes.ravel(), patterns):
        u, v = run_simulation(N=128, F=F, k=k, dt=1.0, T=2000, seed=42)
        ax.imshow(v, cmap='inferno', interpolation='bilinear')
        ax.set_title(f'{name}\nF={F}, k={k}', fontsize=10)
        ax.axis('off')

    plt.tight_layout()
    plt.savefig('turing_patterns.png', dpi=150)
    print("\n  斑图可视化已保存：turing_patterns.png")
    plt.show()

    return t_explicit, t_imex, speedup


# ============================================================
# 主程序入口
# ============================================================

if __name__ == '__main__':

    print("\n" + "="*55)
    print("  Gray-Scott 科研级完整实验套件")
    print("="*55 + "\n")

    # --- 实验1：收敛阶验证 ---
    print("\n[实验1] 收敛阶验证...\n")
    dts, errors, orders = convergence_test(N=64, T=10)

    # --- 实验2：性能对比 + 斑图可视化 ---
    print("\n[实验2] 性能对比 + 斑图可视化...\n")
    t_exp, t_imex, speedup = performance_comparison(N=64, T=200)

    # --- 实验3：(F,k) 参数相图 ---
    # ⚠️ 这个实验较慢（~10-20分钟），建议先跑前两个
    # 如果想快速预览，把 n_F=n_k 改为 4，T 改为 500
    print("\n[实验3] (F,k) 相图扫描（较慢，可先注释掉）...\n")
    # F_vals, k_vals, std_map = phase_diagram_scan(n_F=8, n_k=8, T=1500, N=64)
    # 取消注释上面一行来跑相图（建议先确认前两个实验正常）

    print("\n" + "="*55)
    print("  所有实验完成！")
    print("  输出文件：")
    print("    convergence_test.png  — 收敛阶log-log图")
    print("    turing_patterns.png   — 6种Turing斑图")
    print("    phase_diagram.png     — (F,k)参数相图（若运行）")
    print("="*55 + "\n")
