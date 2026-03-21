# Walkthrough: `vbd_energy.cl` — Houdini VBD 肌肉仿真 OpenCL 内核

> 源文件: `Tutorials/Mine/vbd_energy.cl`
> Side Effects Software (Houdini) 的 VBD (Vertex Block Descent) 可变形体求解器核心能量计算内核。
>
> **Python 对应实现**: `vbd_muscle/` 包 — CPU 原型，实现了 VBD 核心算法子集（Neo-Hookean + Hill 纤维）。

---

## 1. 总体架构

VBD 是一种**逐顶点的块坐标下降**求解器，用于隐式时间积分。其核心思想：

1. 对网格顶点进行**图着色 (Graph Coloring)**，保证同色顶点互不相邻
2. 按颜色分批并行处理，每批内各顶点独立求解一个 **3x3 局部牛顿步**
3. 每个顶点汇总所有关联单元的**能量梯度 (force)** 和 **Hessian**，求解位移增量 `dx = H^{-1} f`

整个 kernel 处理以下能量项：
- **Stable Neo-Hookean (SNH)** 超弹性体积材料
- **各向异性纤维 (Fiber)** 肌肉方向约束
- **弹簧 (Spring / Distance)** 约束
- **软钉 (Soft Pin)** 约束
- **碰撞 (Collision)** 惩罚力 + 摩擦力
- **地面 (Ground)** 惩罚力
- **惯性 (Inertial)** 项（动态）或 **重力**（准静态）
- **Chebyshev 加速器**

### 1.1 OpenCL 代码流总览

```
solveVBD() kernel                               [vbd_energy.cl:967-1280]
  │
  ├── 每 workgroup 处理 1 个顶点 (BLOCKSIZE=16 线程)
  │     idx = coloredpt[get_global_id(0) / lsize]  [L1078-1086]
  │
  ├── 各线程分摊 prim 计算                        [L1110-1169]
  │     for (i = tid; i < nprims; i += lsize):
  │       ├── TETARAPNORMVOL / TETFIBERNORM:
  │       │     tetUpdateVBD()                     [L373-468]
  │       │       ├── mat3fromcols(p0-p3,p1-p3,p2-p3) → Ds    [L394]
  │       │       ├── mat3mul(Ds, Dminv) → F                   [L396]
  │       │       ├── SNH_PK1Hessian(F, mu, lambda) → PK1, H  [L179-237]
  │       │       │     ├── partialJpartialF()                  [L117-126]
  │       │       │     ├── eye9(mu) + addouter9(pjpf)         [L217-220]
  │       │       │     └── crossProduct() × 3                  [L131-177]
  │       │       ├── Fiber_PK1HessianAdd(F, w, ...)            [L295-362]
  │       │       │     ├── calcI4() → SVD 翻转检测             [L241-265]
  │       │       │     └── kron(A,I) + outer(vec(FA))          [L336-361]
  │       │       ├── Dmrows[vtxorder] → fl = -PK1^T * Dmrow   [L410-421]
  │       │       ├── 9×9→3×3 链式法则展开 → J                  [L432-441]
  │       │       ├── projectToSPD(J)                           [L267-291]
  │       │       └── damping: fl -= kdamp*J*disp               [L455-462]
  │       ├── DISTANCE: springUpdateVBD()          [L471-511]
  │       └── PIN: springUpdateVBD() (target=restvector)
  │
  ├── 各线程分摊碰撞计算                          [L1172-1189]
  │     for (i = tid; i < nhits; i += lsize):
  │       collisionUpdate() → f, H                 [L685-846]
  │         └── frictionUpdate()                    [L513-543]
  │
  ├── Local memory binary reduction                [L1192-1219]
  │     buf[tid] 累加 → buf[0] 得到总 f, H
  │
  └── Thread 0: 最终求解                           [L1222-1279]
        ├── groundUpdate()                          [L848-893]
        ├── QUASISTATIC: f += mass*gravity          [L1247-1250]
        │   或 Dynamic: f += m/h²*(y-x), H += m/h²*I  [L1251-1258]
        └── dx = mat3solve_LDLT(H, f); p += dx      [L1271-1277]

辅助 kernels:
  ├── updateOmega()                                [L1292-1311]  Chebyshev ω
  ├── copyToPrevIter()                             [L1313-1325]
  ├── applyOmega()                                 [L1327-1352]  x_acc = ω(x-x_last)+x_last
  ├── initAdaptiveStiffness()                      [L1416-1622]  κ 初始化
  ├── updateAdaptiveCollisionStiffness()           [L1354-1414]  碰撞刚度增长
  └── updateAdaptiveStiffness()                    [L1624-1677]  体积刚度增长
```

### 1.2 Python 实现代码流总览

```
用户入口
  │
  ├── VBDSolver.__init__()                     [solver.py:25-88]
  │     ├── compute_rest_data(nodes, tets)     [fem.py:6-27]      → Dm_inv, volumes
  │     ├── compute_lumped_masses(...)          [fem.py:81-97]     → masses
  │     ├── build_vertex_adjacency(tets)       [coloring.py:7-15] → adj
  │     └── greedy_color(adj)                  [coloring.py:18-40] → colors, color_groups
  │
  ├── solver.step(activation)  [动态]          [solver.py:141-243]
  │     ├── 惯性预测 y = x + h*v + h²*g       [solver.py:165]
  │     └── VBD 迭代 (按颜色分批)              [solver.py:176-234]
  │           ├── 惯性 grad/hess               [solver.py:185-186]
  │           ├── 弹性 grad/hess (per-element)  [solver.py:191-213]
  │           │     ├── compute_deformation_gradient()  [fem.py:30-44]
  │           │     ├── total_pk1()            [constitutive.py:103-112]
  │           │     │     ├── neo_hookean_pk1() [constitutive.py:31-49]
  │           │     │     └── fiber_pk1()       [constitutive.py:56-96]
  │           │     ├── vertex_gradient_from_pk1() [fem.py:66-78]
  │           │     └── vertex_hessian_fd()    [constitutive.py:144-170]
  │           ├── Rayleigh 阻尼               [solver.py:216-218]
  │           ├── project_spd(hess)            [constitutive.py:173-183]
  │           └── Newton 步: dx = H⁻¹(-g)     [solver.py:230-234]
  │
  └── solver.solve_static(activation)  [准静态] [solver.py:249-348]
        └── 同上，但无惯性项，迭代至收敛
```

### 1.3 数据流向图

```
┌─────────────────────────────────────────────────────────────┐
│                     输入 (构造时预计算)                        │
│  nodes_rest ──→ Dm_inv[n_elem,3,3]  静止构型逆矩阵            │
│  tets       ──→ volumes[n_elem]     静止体积                  │
│  density    ──→ masses[n_vert]      集中质量                  │
│  tets       ──→ vertex_elements     顶点-单元邻接表            │
│  tets       ──→ color_groups        图着色分组                 │
│  fiber_dirs ──→ d0[n_elem,3]        纤维方向                  │
└─────────────────────────────────────────────────────────────┐
                          │
                          ▼
┌─────────────────────────────────────────────────────────────┐
│                   每时间步 / 每迭代                            │
│                                                              │
│  x_new[tet] ──→ Ds = [x1-x0, x2-x0, x3-x0]                │
│  Ds, Dm_inv ──→ F = Ds @ Dm_inv          变形梯度 (3×3)      │
│  F, d0      ──→ P = P_iso + P_fiber      PK1 应力 (3×3)     │
│  P, V, b    ──→ grad_i = V * P @ b       顶点梯度 (3,)      │
│  FD(grad)   ──→ H_e                      顶点 Hessian (3×3) │
│  Σ(grad_i)  ──→ grad_total               总梯度              │
│  Σ(H_e)    ──→ hess_total                总 Hessian          │
│  SPD(hess)  ──→ hess_spd                 正定投影             │
│  hess⁻¹(-g) ──→ dx                       位移增量            │
│  x += dx    ──→ x_new                    更新位置            │
└─────────────────────────────────────────────────────────────┘
```

---

## 2. 材料参数：Lame 常数

> **OpenCL**: [vbd_energy.cl:110-114](../Tutorials/Mine/vbd_energy.cl#L110-L114) `computeMuLambda()`:
> ```c
> *mu = E / (2 * (1 + v));
> *lambda = E * v / ((1 + v) * (1 - 2 * v));
> ```

- `E` = 杨氏模量 (stiffness)
- `v` = 泊松比
- `mu` = 剪切模量，控制**形状保持**
- `lambda` = 体积模量，控制**体积保持**

> **Python 对应**: `VBDSolver.__init__()` 直接接收 `mu`（剪切模量）和 `kappa`（体积模量）作为参数 ([solver.py:26-27](../vbd_muscle/solver.py#L26-L27))，无需从 Young's modulus 转换。另有 `sigma0`（峰值等长应力）用于纤维产力。

---

## 3. 变形梯度 F 的计算

对于四面体单元，由四个顶点 `p0, p1, p2, p3` 计算：

```
Ds = [p0-p3, p1-p3, p2-p3]   (当前构型的边矩阵, 3x3)
F  = Ds * Dm^{-1}             (变形梯度)
```

- `Dm^{-1}` 是**静止构型边矩阵的逆**，预计算存储在 `restmatrix` 中
- `J = det(F)` 是体积变化比

> **OpenCL**: [vbd_energy.cl:382-398](../Tutorials/Mine/vbd_energy.cl#L382-L398) `tetUpdateVBD()` 内部:
> ```c
> fpreal V = restlength;                                // 静止体积存在 restlength 中
> mat3load(prim, restmatrix, Dminv);                     // 加载预存的 Dm^{-1}
> mat3fromcols(p0 - p3, p1 - p3, p2 - p3, Ds);          // 当前构型边矩阵 (以 p3 为基准)
> mat3mul(Ds, Dminv, F);                                 // F = Ds * Dm^{-1}
> ```

> **Python 对应**:
>
> 预计算 `Dm_inv` — [fem.py:6-27](../vbd_muscle/fem.py#L6-L27) `compute_rest_data()`:
> ```python
> # fem.py:22-25 — 注意 Python 用 v0 作基准点 (非 v3)
> Dm = np.column_stack([X[v1] - X[v0], X[v2] - X[v0], X[v3] - X[v0]])
> volumes[e] = abs(np.linalg.det(Dm)) / 6.0
> Dm_inv[e] = np.linalg.inv(Dm)
> ```
>
> 运行时计算 F — [fem.py:30-44](../vbd_muscle/fem.py#L30-L44) `compute_deformation_gradient()`:
> ```python
> # fem.py:39-44
> Ds = np.column_stack([x_elem[1]-x_elem[0], x_elem[2]-x_elem[0], x_elem[3]-x_elem[0]])
> F = Ds @ Dm_inv
> ```
>
> **约定差异**: OpenCL 用 `[p0-p3, p1-p3, p2-p3]`（以 v3 为基准），Python 用 `[v1-v0, v2-v0, v3-v0]`（以 v0 为基准）。两者等价，只是局部顶点编号不同。

---

## 4. Stable Neo-Hookean (SNH) 能量

### 4.1 能量密度

基于 [Smith et al. 2018, "Stable Neo-Hookean Flesh Simulation"](https://graphics.pixar.com/library/StableElasticity/)：

重新参数化（Section 3.4），令 `alpha = 1 + mu / (lambda + mu)`：

$$\Psi_{\text{SNH}} = \frac{\mu}{2} \|F\|_F^2 + \frac{\lambda+\mu}{2} (J - \alpha)^2$$

其中 $\|F\|_F^2 = \text{tr}(F^T F)$ 是 Frobenius 范数平方。

> **OpenCL**: [vbd_energy.cl:179-205](../Tutorials/Mine/vbd_energy.cl#L179-L205) `SNH_PK1Hessian()` 开头即计算该参数化:
> ```c
> double lambdamu = (double)lambda + (double)mu;
> double alpha = 1.0 + mu / lambdamu;
> double Jminus1 = det3(F) - alpha;
> double scale = lambdamu * Jminus1;
> ```

> **Python 对应**: 使用 **Modified Neo-Hookean (deviatoric-volumetric split)** 而非 SNH:
>
> [constitutive.py:22-28](../vbd_muscle/constitutive.py#L22-L28) `neo_hookean_energy()`:
> ```python
> # W_iso = (mu/2)(J^{-2/3} I1 - 3) + (kappa/2)(J - 1)^2
> I1_bar = J ** (-2.0 / 3.0) * I1
> return 0.5 * mu * (I1_bar - 3.0) + 0.5 * kappa * (J - 1.0) ** 2
> ```
> 其中 `I1 = tr(F^T F) = sum(F**2)`，`J = det(F)`。

### 4.2 第一 Piola-Kirchhoff 应力 (PK1)

$$P = \mu \cdot F + (\lambda+\mu)(J - \alpha) \cdot \frac{\partial J}{\partial F}$$

其中 $\frac{\partial J}{\partial F}$ 的每一列是 F 另外两列的叉积（Eqn. 19）：

```
pJpF = [F1 x F2,  F2 x F0,  F0 x F1]
```

> **OpenCL**: [vbd_energy.cl:117-126](../Tutorials/Mine/vbd_energy.cl#L117-L126) `partialJpartialF()`:
> ```c
> fpreal3 F12 = cross(Ft[1], Ft[2]);    // ∂J/∂F 第 0 列
> fpreal3 F20 = cross(Ft[2], Ft[0]);    // ∂J/∂F 第 1 列
> fpreal3 F01 = cross(Ft[0], Ft[1]);    // ∂J/∂F 第 2 列
> mat3fromcols(F12, F20, F01, pJpF);
> ```
>
> PK1 组装 ([vbd_energy.cl:205](../Tutorials/Mine/vbd_energy.cl#L205)):
> ```c
> // PK1 = mu * F + (lambda+mu) * (J - alpha) * pJpF
> mat3lincomb2(PK1, F, mu, pJpF, scale);
> ```

> **Python 对应**: [constitutive.py:31-49](../vbd_muscle/constitutive.py#L31-L49) `neo_hookean_pk1()`:
> ```python
> # P = mu * J^{-2/3} * (F - I1/3 * F^{-T}) + kappa * J * (J-1) * F^{-T}
> Finv_T = np.linalg.inv(F).T
> P = mu * J**(-2.0/3.0) * (F - (I1/3.0) * Finv_T) + kappa * J * (J-1.0) * Finv_T
> ```
> **差异**: OpenCL SNH 直接用叉积 `pJpF` 避免求逆；Python 版本直接计算 `F^{-T}`。

### 4.3 Hessian (d^2 Psi / dF^2)

9x9 矩阵，由三部分组成：

$$H_F = \mu \cdot I_9 + (\lambda+\mu) \cdot \text{vec}(\frac{\partial J}{\partial F}) \cdot \text{vec}(\frac{\partial J}{\partial F})^T + \text{HessianJ}$$

其中 `HessianJ` 是 J 对 F 的二阶导数，通过 `crossProduct` 函数构造（Eqn. 29, Section 4.5），
本质上是一个**反对称叉积矩阵**的分块组合。

> **OpenCL**: [vbd_energy.cl:207-236](../Tutorials/Mine/vbd_energy.cl#L207-L236) `SNH_PK1Hessian()` 后半段:
> ```c
> // 第 1 项: mu * I_9
> eye9(H, mu);
> // 第 2 项: (lambda+mu) * outer(vec(pJpF), vec(pJpF))
> mat3tovec9(pJpF, pjpf);
> addouter9(H, pjpf, lambdamu);
> // 第 3 项: 叉积 Hessian (Eqn. 29)
> crossProduct(F, 0, scale, f0hat);  // 构建 3 个 9-elem 反对称叉积块
> crossProduct(F, 1, scale, f1hat);
> crossProduct(F, 2, scale, f2hat);
> // 将 f0hat/f1hat/f2hat 散布到 9x9 矩阵的对应位置
> for (int j = 0; j < 3; j++)
> for (int i = 0; i < 3; i++) {
>     H[i*9 + j+3]     += -f2hat[fidx];
>     H[(i+3)*9 + j]   +=  f2hat[fidx];  // 反对称
>     // ... f1hat, f0hat 类似
> }
> ```
>
> `crossProduct()` 函数 ([vbd_energy.cl:131-177](../Tutorials/Mine/vbd_energy.cl#L131-L177)) 对应 SNH 论文 Eqn. 29 中 J 对 F 的二阶导——本质是 F 各列分量构成的**反对称矩阵** (skew-symmetric)。

> **Python 对应**: 未解析求 Hessian，改用**有限差分**近似:
>
> [constitutive.py:144-170](../vbd_muscle/constitutive.py#L144-L170) `vertex_hessian_fd()`:
> ```python
> # 对每个自由度 d=0,1,2 做微扰
> for d in range(3):
>     x_pert = x_elem.copy()
>     x_pert[local_idx, d] += eps        # eps = 1e-7
>     F_pert = compute_deformation_gradient(x_pert, Dm_inv)
>     P_pert = total_pk1(F_pert, ...)
>     g_pert = vertex_gradient_from_pk1(P_pert, volume, b_vec)
>     H[:, d] = (g_pert - g0) / eps      # 前向差分
> ```
> 这是一个 **3×3** 的逐顶点 Hessian（已经在 x 空间），不需要 9×9 → 3×3 的转换。

---

## 5. 各向异性纤维 (Fiber) 约束 — 肌肉方向

### 5.1 核心思想

在肌肉仿真中，纤维方向 `w`（材料空间中的单位向量）表示**肌纤维走向**。
纤维约束是一个**各向异性 ARAP (As-Rigid-As-Possible)** 能量，沿纤维方向允许可控的伸缩。

### 5.2 不变量

- $I_5 = \|F^T w\|^2 = w^T (F^T F) w$：纤维方向的拉伸平方
- $I_4 = w^T S w$：纤维方向的有符号拉伸（通过 SVD 得到拉伸矩阵 $S = V \Sigma V^T$）
- $\text{sign}(I_4)$：检测纤维方向是否**翻转**（inversion）

> **OpenCL**: [vbd_energy.cl:305-321](../Tutorials/Mine/vbd_energy.cl#L305-L321) `Fiber_PK1HessianAdd()`:
> ```c
> fpreal3 FwT = mat3Tvecmul(F, w);       // F^T * w
> const double I5 = dot(FwT, FwT);        // I5 = ||F^T w||^2
> ```
> I4 计算 — [vbd_energy.cl:241-265](../Tutorials/Mine/vbd_energy.cl#L241-L265) `calcI4()`:
> ```c
> if (det3(F) < 0.0f) {                   // 仅在 J<0 (有翻转) 时做 SVD
>     svd3(F, U, Sigma, V);
>     // S = V * Sigma * V^T (材料空间拉伸矩阵)
>     fpreal3 Sw = mat3vecmul(S, w);
>     I4 = dot(w, Sw);                    // I4 = w^T S w
> }
> ```

### 5.3 能量与导数

$$\frac{\partial \Psi_{\text{fiber}}}{\partial I_5} = \mu \left(1 - \text{sign}(I_4) \cdot \text{fiberscale} \cdot \frac{1}{\sqrt{I_5}}\right)$$

- `fiberscale = 0` → 标准各向异性 ARAP（纤维方向和其他方向等同）
- `fiberscale > 0` → 纤维方向可自由伸缩（模拟肌肉沿纤维方向的柔软性）
- `fiberscale = 1` → 纤维方向完全不提供刚度（静止长度处零力）

PK1 贡献：
$$P_{\text{fiber}} = \frac{\partial \Psi}{\partial I_5} \cdot F \cdot A, \quad A = w w^T$$

> **OpenCL**: [vbd_energy.cl:313-334](../Tutorials/Mine/vbd_energy.cl#L313-L334):
> ```c
> const double dPsidI5 = mu * (1.0 - SI4 * fiberscale * sqrtI5inv);
> outerprod3(w, w, A);                    // A = w w^T
> mat3mul(F, A, FA);                      // FA = F @ A
> // PK1 += dPsidI5 * FA
> mat3lincomb2(PK1, PK1, 1.0f, FA, dPsidI5);
> ```

> **Python 对应**: 使用 **Hill-type 肌肉模型** 替代 ARAP 纤维，产力基于生理曲线:
>
> [constitutive.py:56-96](../vbd_muscle/constitutive.py#L56-L96) `fiber_pk1()`:
> ```python
> Fd0 = F @ d0                           # 变形后纤维向量 (3,)
> l_tilde = np.linalg.norm(Fd0)          # 归一化纤维长度 = ||F d0||
>
> # Hill 分解 (OpenSim 约定)
> fL  = active_force_length(l_tilde)     # f_L(l~)  [dgf_curves.py:71-82]
> fPE = passive_force_length(l_tilde)    # f_PE(l~) [dgf_curves.py:99-114]
>
> active      = activation * fL * fv_multiplier
> con_passive = fPE
> f_total     = sigma0 * (active + con_passive)
>
> # PK1: P_fiber = (f_total / l~) * outer(Fd0, d0)
> return (f_total / l_tilde) * np.outer(Fd0, d0)
> ```
>
> **数据流**: `F` + `d0` → `l_tilde` → DGF 曲线查表 → `f_total` → PK1 应力张量
>
> **关键差异**:
> | 属性 | OpenCL (ARAP fiber) | Python (Hill fiber) |
> |------|---------------------|---------------------|
> | 纤维力来源 | 几何 ARAP + fiberscale | 生理 f_L(l~) + f_PE(l~) |
> | 主动力 | 无（几何约束） | `a * f_L * f_V * σ₀` |
> | 被动力 | fiberscale 控制刚度 | 指数被动曲线 f_PE |
> | 不变量 | I₅ = ‖Fᵀw‖² | l~ = ‖Fd₀‖（等价于 √I₅） |
>
> DGF 曲线实现 — [dgf_curves.py](../vbd_muscle/dgf_curves.py):
> - **Active f-l**: 3 个 Gaussian-like 项，参数 b11-b43 ([dgf_curves.py:19-33](../vbd_muscle/dgf_curves.py#L19-L33))
> - **Passive f-l**: 指数曲线 `(exp(kPE*(l-1)/e0) - offset) / denom` ([dgf_curves.py:99-114](../vbd_muscle/dgf_curves.py#L99-L114))
> - **Force-velocity**: sinh 反函数 ([dgf_curves.py:130-145](../vbd_muscle/dgf_curves.py#L130-L145))

### 5.4 Hessian 贡献

$$H_{\text{fiber}} = \frac{\partial \Psi}{\partial I_5} \cdot \text{kron}(A, I_3) + \frac{\partial^2 \Psi}{\partial I_5^2} \cdot \text{vec}(FA) \cdot \text{vec}(FA)^T$$

- 第一项：Kronecker 积 $A \otimes I_3$，对应 $I_5$ 的 Hessian
- 第二项：仅当 `fiberscale > 0` 时存在，$\frac{\partial^2 \Psi}{\partial I_5^2} = \mu \cdot \text{sign}(I_4) \cdot \text{fiberscale} \cdot I_5^{-3/2}$

> **OpenCL**: [vbd_energy.cl:336-361](../Tutorials/Mine/vbd_energy.cl#L336-L361):
> ```c
> // 第 1 项: dPsidI5 * kron(A, I3) — 展开为 9x9 散点加法
> mat3tovec9(A, v);
> for (int y = 0; y < 3; y++)
> for (int x = 0; x < 3; x++) {
>     for (int i = 0; i < 3; i++)
>         H[(x3+i)*9 + y3+i] += dPsidI5 * v[aidx];
> }
> // 第 2 项: d²Psi/dI5² * vec(FA) * vec(FA)^T  (仅 fiberscale > 0)
> if (fiberscale > 0.0f) {
>     mat3tovec9(FA, v);
>     addouter9(H, v, mu * SI4 * fiberscale * sqrtI5inv * sqrtI5inv * sqrtI5inv);
> }
> ```

> **Python 对应**: 纤维 Hessian 也包含在 `vertex_hessian_fd()` 的有限差分中——因为 `total_pk1()` 已经加上了 `fiber_pk1()`，所以差分自动捕获纤维对 Hessian 的贡献。无需单独计算。

### 5.5 约束类型

- `TETARAPNORMVOL`：SNH 体积材料 **+** 可选的纤维约束（`kfiber > 0` 时叠加）
- `TETFIBERNORM`：纯纤维约束（无体积项）

> **OpenCL**: [vbd_energy.cl:401-408](../Tutorials/Mine/vbd_energy.cl#L401-L408) `tetUpdateVBD()` 内:
> ```c
> if (type == TETARAPNORMVOL) {
>     SNH_PK1Hessian(F, mu, lambda, PK1, dPdF);
>     if (kfiber > 0)
>         Fiber_PK1HessianAdd(F, vload4f(prim, restvector).xyz,
>                             fiberscale, kfiber, PK1, dPdF);
> }
> if (type == TETFIBERNORM)
>     Fiber_PK1Hessian(F, vload4f(prim, restvector).xyz,
>                      fiberscale, mu, PK1, dPdF);
> ```

> **Python 对应**: [constitutive.py:103-112](../vbd_muscle/constitutive.py#L103-L112) `total_pk1()` 总是叠加两项：
> ```python
> P = neo_hookean_pk1(F, mu, kappa)       # 各向同性体积
> if sigma0 > 0:
>     P += fiber_pk1(F, d0, sigma0, activation, ...)  # Hill 纤维
> ```
> 用 `sigma0 > 0` 控制纤维是否激活，等价于 OpenCL 的 `kfiber > 0`。

---

## 6. 弹簧约束 (Spring / Distance)

### 6.1 能量

$$E = \frac{1}{2} k_s (l - l_0)^2$$

### 6.2 力与 Hessian

$$f = -k_s (l - l_0) \hat{n}, \quad \hat{n} = \frac{p_0 - p_1}{\|p_0 - p_1\|}$$

$$H = k_s \hat{n} \hat{n}^T + k_s \frac{l - l_0}{l} (I - \hat{n}\hat{n}^T)$$

**注意**：第二项仅在**拉伸** ($l > l_0$) 时添加。压缩时省略以保证 Hessian 半正定
（Section 13.4, Dynamic Deformables; Section 3.1, Choi "Stable but Responsive Cloth"）。

> **OpenCL**: [vbd_energy.cl:471-511](../Tutorials/Mine/vbd_energy.cl#L471-L511) `springUpdateVBD()`:
> ```c
> fpreal3 n = pq / l;
> fpreal scale = kstiff * (l - l0);
> *f -= scale * n;                           // f = -ks * (l - l0) * n
> outerprod3(n, n, G);
> mat3scaleip(G, kstiff);                    // G = ks * n*n^T
> if (l > l0)                                // 仅拉伸时加第二项
>     mat3lcombine(scale / l, I, l0 / l, G, G);  // G += ks*(1-l0/l)*(I-n*n^T)
> ```
> 弹簧+阻尼后续处理 ([vbd_energy.cl:500-507](../Tutorials/Mine/vbd_energy.cl#L500-L507)) 与 tet 材料阻尼逻辑相同。

---

## 7. 从 F 空间到 x 空间的转换

能量的梯度和 Hessian 首先在 **F 空间** (9-dim) 计算，然后通过链式法则转换到**位置空间** (3-dim)：

### 7.1 力（梯度）

$$f_i = -V \cdot P^T \cdot d_i$$

其中 $d_i$ 是 $D_m^{-1}$ 对应当前顶点的行（第4个顶点的行为 $-d_0 - d_1 - d_2$），$V$ 是静止体积。

> **OpenCL**: [vbd_energy.cl:410-421](../Tutorials/Mine/vbd_energy.cl#L410-L421) `tetUpdateVBD()` 内:
> ```c
> // 构造 Dm^{-1} 的行向量 (d_i)
> Dmrows[0] = Dminv[0];
> Dmrows[1] = Dminv[1];
> Dmrows[2] = Dminv[2];
> Dmrows[3] = -Dminv[0] - Dminv[1] - Dminv[2];  // 第 4 号顶点 (p3)
> fpreal3 Dmrow = Dmrows[vtxorder];               // 当前顶点对应的行
> // 力 = -PK1^T * Dmrow
> fl -= mat3Tvecmul(PK1, Dmrow);
> ```

> **Python 对应**: [fem.py:47-63](../vbd_muscle/fem.py#L47-L63) `get_b_vec()` + [fem.py:66-78](../vbd_muscle/fem.py#L66-L78) `vertex_gradient_from_pk1()`:
> ```python
> # get_b_vec: 提取 Dm_inv 对应行 (即 d_i)
> if local_idx == 0:
>     b = -(Dm_inv[0] + Dm_inv[1] + Dm_inv[2])  # 第 0 号顶点
> else:
>     b = Dm_inv[local_idx - 1]                   # 第 1/2/3 号顶点
>
> # vertex_gradient_from_pk1: grad = V * P @ b
> return volume * (P @ b_vec)
> ```
> 注意 Python 中 `grad = V * P @ b`（非 `P^T`），因为 `b_vec` 直接取自 `Dm_inv` 的行，
> 这里的符号约定使 `P @ b` 与 OpenCL 中 `P^T * d` 等价（只是基准顶点不同导致矩阵转置关系不同）。

### 7.2 Hessian

$$J_i = V \cdot \left(\frac{\partial F}{\partial x_i}\right)^T \cdot \frac{\partial^2 \Psi}{\partial F^2} \cdot \frac{\partial F}{\partial x_i}$$

这是一个 9x9 到 3x3 的张量"链式法则"收缩，代码中直接展开乘法以利用对称性。

> **OpenCL**: [vbd_energy.cl:423-441](../Tutorials/Mine/vbd_energy.cl#L423-L441) `tetUpdateVBD()` 内的显式展开:
> ```c
> // J = (dFdx.T @ dPdF) @ dFdx  where dFdx 由 Dmrow 的 3 个分量 m1,m2,m3 决定
> fpreal m1 = Dmrow.x, m2 = Dmrow.y, m3 = Dmrow.z;
> // 直接展开 3x3 = 3x9 @ 9x9 @ 9x3，利用对称性 (J01=J10, J02=J20, J12=J21)
> J[0].s0 = m1*(dPdF[0*9+0]*m1 + dPdF[3*9+0]*m2 + dPdF[6*9+0]*m3)
>         + m2*(dPdF[0*9+3]*m1 + dPdF[3*9+3]*m2 + dPdF[6*9+3]*m3)
>         + m3*(dPdF[0*9+6]*m1 + dPdF[3*9+6]*m2 + dPdF[6*9+6]*m3);
> // ... 6 个独立分量，对称 3 个直接复用
> J[1].s0 = J[0].s1;  J[2].s0 = J[0].s2;  J[2].s1 = J[1].s2;
> ```
>
> 然后乘以体积并做 SPD 投影 ([vbd_energy.cl:446-453](../Tutorials/Mine/vbd_energy.cl#L446-L453)):
> ```c
> fl *= V;
> mat3scaleip(J, V);
> projectToSPD(J);    // 保证半正定
> ```

> **Python 对应**: 直接用有限差分跳过了这个链式法则步骤。`vertex_hessian_fd()` ([constitutive.py:144-170](../vbd_muscle/constitutive.py#L144-L170)) 在 **x 空间**对微扰顶点位置做前向差分，直接得到 3×3 的 Hessian，无需构造 9×9 矩阵再收缩。

---

## 8. SPD 投影（正定性保证）

高体积刚度可能导致 Hessian 出现负特征值。代码通过**绝对值特征值过滤**投影回 SPD：

```
H → L * diag(|eig_i|) * L^T
```

基于 ["Stabler Neo-Hookean Simulation: Absolute Eigenvalue Filtering for Projected Newton"]。

这保证了每个局部 Hessian 块是正定的，从而整体 Hessian 也是正定的。

> **OpenCL**: [vbd_energy.cl:267-291](../Tutorials/Mine/vbd_energy.cl#L267-L291) `projectToSPD()`:
> ```c
> mat3makesym(H);                               // 强制对称
> if (mat3isPD(H)) return;                       // 已正定则跳过
> // H = L * abs(eigh(H)) * L^T
> qtomat3T(svd3_jacobi_eigen_analysis(H), L);    // Jacobi 特征分解
> const fpreal3 eps = 1e-6;
> fpreal3 eigs = max(fabs(diag3(H)), eps);        // |eig| + clamp
> mat3diag(eigs, H);
> mat3mul(L, H, LH);
> mat3mulT(LH, L, H);                            // 重构 SPD 矩阵
> mat3makesym(H);                                 // 再次强制对称
> ```

> **Python 对应**: [constitutive.py:173-183](../vbd_muscle/constitutive.py#L173-L183) `project_spd()`:
> ```python
> H = 0.5 * (H + H.T)                       # 对称化
> eigvals, eigvecs = np.linalg.eigh(H)
> eigvals = np.maximum(eigvals, 0.0)          # 截断负特征值到 0
> return eigvecs @ np.diag(eigvals) @ eigvecs.T
> ```
> **差异**: OpenCL 用 `|eig|`（绝对值），Python 用 `max(eig, 0)`（截断到零）。截断更保守但同样保证半正定。
> 调用点在 [solver.py:225-226](../vbd_muscle/solver.py#L225-L226)，之后还加了微小正则化 `+ 1e-8 * I`。

---

## 9. 阻尼 (Damping)

Rayleigh 型刚度阻尼，按时间步预缩放 `kdamp = dampingratio / dt`：

$$f_{\text{damp}} = -k_{\text{damp}} \cdot H \cdot (x - x_{\text{prev}})$$

$$H_{\text{damped}} = (1 + k_{\text{damp}}) \cdot H$$

> **OpenCL**: [vbd_energy.cl:455-462](../Tutorials/Mine/vbd_energy.cl#L455-L462) `tetUpdateVBD()` 末尾 + [L1122](../Tutorials/Mine/vbd_energy.cl#L1122) `kdamp` 预乘:
> ```c
> kdamp = dampingratio[prim] / dt;              // 预乘 1/dt (L1122)
> if (kdamp > 0.0f) {
>     fpreal3 disp = vload3f(pt0, P) - vload3f(pt0, pprev);
>     fl -= mat3vecmul(J, kdamp * disp);        // f_damp = -kdamp * H * disp
>     mat3scaleip(J, 1 + kdamp);                // H *= (1 + kdamp)
> }
> ```

> **Python 对应**: [solver.py:216-218](../vbd_muscle/solver.py#L216-L218) (仅在动态 `step()` 中):
> ```python
> disp = x_new[vi] - x_old[vi]                           # 当前步位移
> grad_i += (self.damping / h) * (hess_elastic @ disp)   # 阻尼力
> hess_i += hess_elastic + (self.damping / h) * hess_elastic  # 阻尼 Hessian
> ```
> 准静态求解 `solve_static()` ([solver.py:249-348](../vbd_muscle/solver.py#L249-L348)) 不含阻尼项。

---

## 10. 碰撞处理

### 10.1 Point-Triangle 碰撞

> **OpenCL**: [vbd_energy.cl:685-846](../Tutorials/Mine/vbd_energy.cl#L685-L846) `collisionUpdate()`:

- 使用预计算的碰撞 UV 和法线（`hituv`, `hitnml`），或实时计算最近点（`closestpttriangle`）
- 碰撞深度：`d = hitrad - dot(diff, n)`
- 碰撞力：`f_col = k_col * d * n`（惩罚力）
- 碰撞 Hessian：`H_col = k_col * n * n^T`
- 力按重心坐标分配到各顶点

> ```c
> // vbd_energy.cl:758-789
> fpreal depth = dot(diff, n);
> fpreal d = hitrad - depth;
> fpreal lambda = kcol * d;              // 碰撞力大小
> fpreal3 cf = lambda * n;              // 碰撞力 = k*d*n
> outerprod3(n, n, cH);
> mat3scaleip(cH, kcol);                // Hessian = k * n*n^T
> ```

### 10.2 Edge-Edge 碰撞

> **OpenCL**: [vbd_energy.cl:658-682](../Tutorials/Mine/vbd_energy.cl#L658-L682) `closestptedges()` + [L742-757](../Tutorials/Mine/vbd_energy.cl#L742-L757):

- 通过 `closestptedges` 计算两边最近点参数 `(u, v)`
- 类似的惩罚力公式，按插值权重分配

### 10.3 地面碰撞

$$d = r - (p - \text{origin}) \cdot n$$

当 `d > 0` 时施加惩罚力 `f = k_col * d * n`。

> **OpenCL**: [vbd_energy.cl:848-893](../Tutorials/Mine/vbd_energy.cl#L848-L893) `groundUpdate()`:
> ```c
> fpreal d = rad - dot(p - origin, n);
> if (d <= 0) return 0;
> fpreal lambda = kcol * d;
> *f += lambda * n;                      // 地面惩罚力
> outerprod3(n, n, N);
> mat3lcombine(kcol, N, 1, H, H);       // H += kcol * n*n^T
> ```

### 10.4 摩擦力 (IPC Friction)

基于 [IPC Toolkit](https://github.com/ipc-sim/ipc-toolkit) 的光滑摩擦模型：

1. 构建切平面基 $T = [b_0, b_1]$ (3x2 矩阵)
2. 投影位移到切平面：$u = T^T \Delta x$ (2D 切向位移)
3. Mollified friction：

$$f_1(u) / \|u\| = \begin{cases} 1/\|u\| & \|u\| > \epsilon_U \\ (-\|u\|/\epsilon_U + 2) / \epsilon_U & \|u\| \leq \epsilon_U \end{cases}$$

4. 摩擦力：$f_{\text{fric}} = -\mu_s \lambda \cdot f_1/\|u\| \cdot T u$
5. 摩擦 Hessian：$H_{\text{fric}} = \mu_s \lambda \cdot f_1/\|u\| \cdot T T^T$

> **OpenCL**: [vbd_energy.cl:513-543](../Tutorials/Mine/vbd_energy.cl#L513-L543) `frictionUpdate()`:
> ```c
> fpreal f1_SF_over_x = (uNorm > epsU) ? 1/uNorm : (-uNorm/epsU + 2)/epsU;
> fpreal3 Tu = (fpreal3)(dot(T[0], u), dot(T[1], u), dot(T[2], u));
> fpreal scale = mu * lambda * f1_SF_over_x;
> *f -= scale * Tu;                      // 摩擦力
> // H += scale * T @ T^T               // 摩擦 Hessian
> H[0] += scale * (fpreal3)(dot(T[0], T[0]), dot(T[0], T[1]), dot(T[0], T[2]));
> // ...
> ```
> 切平面基构造 — [vbd_energy.cl:564-572](../Tutorials/Mine/vbd_energy.cl#L564-L572) `getFrameOfReference()` (Revisited ONB)。

> **Python 对应**: `vbd_muscle` 当前 **未实现** 碰撞检测。CPU 原型仅处理弹性+纤维约束与边界条件（Dirichlet 固定/prescribed）。碰撞属于 Phase 4 目标。

---

## 11. 惯性项与时间积分

### 11.1 动态模式

$$f_{\text{inertia}} = \frac{m}{\Delta t^2} (\tilde{x} - x)$$

$$H_{\text{inertia}} = \frac{m}{\Delta t^2} I_3$$

其中 $\tilde{x}$ 是惯性预测位置（`inertial`），包含了速度外推和外力。

> **OpenCL**: [vbd_energy.cl:1251-1258](../Tutorials/Mine/vbd_energy.cl#L1251-L1258) `solveVBD()` 内 (thread 0):
> ```c
> // Dynamic: 惯性项
> fpreal m_dt2 = mass[idx] / (dt * dt);
> f += m_dt2 * (vload3f(idx, inertial) - p);   // f += m/h² * (y - x)
> H[0].s0 += m_dt2;                             // H += m/h² * I
> H[1].s1 += m_dt2;
> H[2].s2 += m_dt2;
> ```

### 11.2 准静态模式 (`QUASISTATIC`)

不含惯性项，仅加外力（重力）：

$$f_{\text{ext}} = m \cdot g$$

> **OpenCL**: [vbd_energy.cl:1247-1250](../Tutorials/Mine/vbd_energy.cl#L1247-L1250):
> ```c
> #ifdef QUASISTATIC
> f += mass[idx] * asfpreal3(gravity);           // 仅加重力
> #endif
> ```

> **Python 对应**:
>
> **动态** `step()` — [solver.py:164-186](../vbd_muscle/solver.py#L164-L186):
> ```python
> # 惯性预测: y = x + h*v + h²*g
> y = self.x + h * self.v + h**2 * self.gravity[np.newaxis, :]   # L165
>
> # 惯性梯度和 Hessian (per-vertex)
> grad_i = (mi / h**2) * (x_new[vi] - y[vi])    # L185
> hess_i = (mi / h**2) * np.eye(3)               # L186
> ```
>
> **准静态** `solve_static()` — [solver.py:249-348](../vbd_muscle/solver.py#L249-L348):
> ```python
> # 无惯性项: grad_i = 0, hess_i = 0 初始化
> grad_i = np.zeros(3)                            # L291
> hess_i = np.zeros((3, 3))                       # L292
> # 仅累加弹性贡献，无重力外力项
> ```
> **注意**: 准静态模式下重力通过边界条件（外加力/位移）间接施加，而非直接作为 body force。

---

## 12. 逐顶点求解（主 kernel `solveVBD`）

### 12.1 并行策略

> **OpenCL**: [vbd_energy.cl:959-961](../Tutorials/Mine/vbd_energy.cl#L959-L961) + [L967-969](../Tutorials/Mine/vbd_energy.cl#L967-L969):
> ```c
> #define BLOCKSIZE 16
> __attribute__((reqd_work_group_size(BLOCKSIZE, 1, 1)))
> kernel void solveVBD(...)
> ```

- 每个工作组 (workgroup, BLOCKSIZE=16 个线程) 处理**一个顶点**
- 组内线程**分摊**该顶点关联的多个 prim 和碰撞的计算
- 通过 **local memory + binary reduction** 汇总 `f` (3D) 和 `H` (3x3)

> **OpenCL 数据分摊**: [vbd_energy.cl:1109-1169](../Tutorials/Mine/vbd_energy.cl#L1109-L1169):
> ```c
> // 每个线程处理 nprims 中的一部分 (跨步 = workgroup size)
> for(int i = tid; i < nprims; i += lsize) {
>     int prim = ptprims[primidx + i];
>     // ... 计算 f, H 贡献
> }
> ```
>
> **Local memory reduction**: [vbd_energy.cl:1192-1219](../Tutorials/Mine/vbd_energy.cl#L1192-L1219):
> ```c
> // 存入 local memory
> __local accum_t *lbuf = buf + tid * LMEMSIZE;
> vstore3(toaccum3(f), 0, lbuf);     // f (3)
> vstore3(toaccum3(H[0]), 1, lbuf);  // H 第 0 行 (3)
> vstore3(toaccum3(H[1]), 2, lbuf);  // H 第 1 行 (3)
> vstore3(toaccum3(H[2]), 3, lbuf);  // H 第 2 行 (3)
> barrier(CLK_LOCAL_MEM_FENCE);
> // Binary reduction: 每次折半累加
> for(int offset = lsize/2; offset > 0; offset >>= 1) {
>     if (tid < offset && tid + offset < nvals) {
>         // lbuf[tid] += lbuf[tid + offset]
>     }
>     barrier(CLK_LOCAL_MEM_FENCE);
> }
> ```

### 12.2 求解

汇总所有能量贡献后，thread 0 执行：

```
dx = H^{-1} * f     (通过 LDLT 分解求解 3x3 系统)
x_new = x + dx
```

由于 H 已经保证 SPD，LDLT 分解是安全的。

> **OpenCL**: [vbd_energy.cl:1261-1278](../Tutorials/Mine/vbd_energy.cl#L1261-L1278) `solveVBD()` thread 0:
> ```c
> // LDLT 求解 dx = H^{-1} * f (H 已 SPD)
> fpreal3 dx = mat3solve_LDLT(H, f);
> p += dx;
> vstore3f(p, idx, P);                   // 更新顶点位置
> ```

> **Python 对应**: 完整的 VBD 主循环在 [solver.py:176-234](../vbd_muscle/solver.py#L176-L234) (动态) / [solver.py:283-348](../vbd_muscle/solver.py#L283-L348) (准静态):
>
> ```python
> # solver.py:176-234 — VBD 主循环
> for _iter in range(self.n_iterations):            # 外迭代
>     for color_idx in range(self.n_colors):         # 按颜色分批
>         for vi in self.color_groups[color_idx]:     # 同色顶点可并行
>             if vi in self.fixed_vertices: continue
>
>             # 累加所有关联单元的 grad + hess
>             for elem_idx, local_idx in self.vertex_elements[vi]:  # L191
>                 F = compute_deformation_gradient(...)    # L195-196
>                 P = total_pk1(...)                        # L197-200
>                 grad_i += vertex_gradient_from_pk1(...)   # L203-205
>                 hess_i += vertex_hessian_fd(...)          # L207-213
>
>             hess_i = project_spd(hess_i) + 1e-8*I        # L225-226
>             dx = np.linalg.solve(hess_i, -grad_i)        # L230 (LU 分解)
>             x_new[vi] += dx                               # L234
> ```
>
> **并行 vs 串行**:
> - OpenCL: workgroup 内多线程并行处理单顶点的多个 prim，同色顶点跨 workgroup 并行
> - Python: 三层串行 for 循环，`color_groups` 结构保留了并行化的可能性
>
> **图着色**: [coloring.py:7-40](../vbd_muscle/coloring.py#L7-L40)
> ```python
> adj = build_vertex_adjacency(tets, n_verts)   # 从四面体构建邻接表
> colors, n_colors, color_groups = greedy_color(adj, n_verts)  # 贪心着色
> ```

---

## 13. Chebyshev 加速

VBD 收敛较慢（类似 Gauss-Seidel），通过 **Chebyshev 半迭代加速** 提速：

$$\omega_1 = 1, \quad \omega_2 = \frac{2}{2 - \rho^2}, \quad \omega_{k+1} = \frac{4}{4 - \rho^2 \omega_k}$$

$$x_{\text{acc}} = \omega (x_{\text{new}} - x_{\text{last}}) + x_{\text{last}}$$

- `rho` 是谱半径估计
- 碰撞点 (`fallback`) 和零质量点**不加速**，避免振荡

相关 kernels：`updateOmega`, `copyToPrevIter`, `applyOmega`。

> **OpenCL**:
> - [vbd_energy.cl:1282-1290](../Tutorials/Mine/vbd_energy.cl#L1282-L1290) `getAcceleratorOmega()`:
>   ```c
>   if (order == 1) return 1;
>   if (order == 2) return 2 / (2 - rho*rho);
>   return 4.0 / (4.0 - rho*rho * prevOmega);
>   ```
> - [vbd_energy.cl:1327-1352](../Tutorials/Mine/vbd_energy.cl#L1327-L1352) `applyOmega()`:
>   ```c
>   if (mass[idx] == 0.0 || fallback[idx]) return;    // 固定点/碰撞点不加速
>   vstore3(*omega * (p - plast) + plast, idx, P);     // x_acc = ω(x_new - x_last) + x_last
>   ```

> **Python 对应**: `vbd_muscle` 当前 **未实现** Chebyshev 加速。每次迭代使用标准 Gauss-Seidel 更新。

---

## 14. 自适应碰撞刚度

### 14.1 `initAdaptiveStiffness`

初始化时估算碰撞刚度缩放因子 $\kappa$：

$$\kappa = \max\left(\kappa_{\text{prev}},\; -\frac{g_c \cdot g_E}{\|g_c\|^2}\right)$$

- $g_c$ = 碰撞能量梯度
- $g_E$ = 材料能量梯度 + 惯性梯度
- 物理含义：使碰撞力至少能平衡材料力在碰撞方向的分量

> **OpenCL**: [vbd_energy.cl:1416-1622](../Tutorials/Mine/vbd_energy.cl#L1416-L1622) `initAdaptiveStiffness()`, 关键行:
> ```c
> // vbd_energy.cl:1607-1609
> fpreal kappa = collisionstiffnessscale[idx];
> kappa = max(kappa, -dot(cf, f) / cfnormsqr);  // cf=碰撞梯度, f=材料+惯性梯度
> collisionstiffnessscale[idx] = min(maxinitialstiffscale, (float)kappa);
> ```

### 14.2 `updateAdaptiveCollisionStiffness`

迭代中如果碰撞深度增大（碰撞恶化），则逐步增大碰撞刚度：

```
if maxdepth > prevmaxdepth:
    scale *= stiffmult      (乘法增长)
    scale = min(scale, maxstiffscale)
```

> **OpenCL**: [vbd_energy.cl:1354-1414](../Tutorials/Mine/vbd_energy.cl#L1354-L1414) `updateAdaptiveCollisionStiffness()`:
> ```c
> // vbd_energy.cl:1409-1413
> if (prevmaxdepth > 0 && maxdepth > 0 && maxdepth > prevmaxdepth)
>     scale = min(scale * stiffmult, (fpreal)maxstiffscale);
> maxdepth_inout[idx] = maxdepth;
> colstiffscale_inout[idx] = scale;
> ```

### 14.3 `updateAdaptiveStiffness`（体积刚度）

对体积约束误差 $C = J - 1$ 进行自适应增强：

```
curstiff += beta * |C|
scale = min(1, curstiff / maxstiff)
```

> **OpenCL**: [vbd_energy.cl:1624-1677](../Tutorials/Mine/vbd_energy.cl#L1624-L1677) `updateAdaptiveStiffness()`:
> ```c
> // 重新计算 F 以获取当前 J
> mat3mul(Ds, Dminv, F);
> fpreal C = det3(F) - 1;                       // 体积约束误差
> fpreal curstiff = maxstiff * scale;
> curstiff += beta * fabs(C);                    // 按误差增长
> scale = curstiff / maxstiff;
> volumestiffnessscale[idx] = min((fpreal)1, scale);  // clamp to 1
> ```

> **Python 对应**: `vbd_muscle` 当前 **未实现** 自适应刚度。材料参数 `mu`, `kappa`, `sigma0` 在构造时固定。准静态求解中有**步长限制**作为替代稳定措施 ([solver.py:337-340](../vbd_muscle/solver.py#L337-L340)):
> ```python
> if dx_norm > max_step:
>     dx = dx * (max_step / dx_norm)
> ```

---

## 15. 关键数据结构与约定

> **OpenCL**: 这些属性作为 `solveVBD()` kernel 的 global buffer 参数传入，见 [vbd_energy.cl:969-1066](../Tutorials/Mine/vbd_energy.cl#L969-L1066)。

| 属性 | 存储 | 说明 | OpenCL 读取位置 |
|------|------|------|----------------|
| `restlength` | per-prim | 弹簧静止长度 / 四面体静止体积 | [L1119](../Tutorials/Mine/vbd_energy.cl#L1119): `rl = restlength[prim]` |
| `restmatrix` | per-prim (9 floats) | $D_m^{-1}$，静止构型边矩阵的逆 | [L392](../Tutorials/Mine/vbd_energy.cl#L392): `mat3load(prim, restmatrix, Dminv)` |
| `restvector` | per-prim (4 floats) | 纤维方向 `w` / Soft Pin 目标位置 | [L405](../Tutorials/Mine/vbd_energy.cl#L405): `vload4f(prim, restvector).xyz` |
| `stiffness` | per-prim | 形状刚度 ($\mu$) | [L1113](../Tutorials/Mine/vbd_energy.cl#L1113): `kstiff = stiffness[prim]` |
| `volumestiffness` | per-prim | 体积刚度 ($\lambda$) | [L1131](../Tutorials/Mine/vbd_energy.cl#L1131): `kvol = volumestiffness[prim]` |
| `fiberstiffness` | per-prim | 纤维额外刚度 | [L1140](../Tutorials/Mine/vbd_energy.cl#L1140): `kfiber = fiberstiffness[prim]` |
| `fiberscale` | per-prim | 纤维伸缩自由度 (0=各向同性, 1=完全自由) | [L1137](../Tutorials/Mine/vbd_energy.cl#L1137): `fiberscale = fiberscale_in[prim]` |
| `dampingratio` | per-prim | 阻尼系数 | [L1122](../Tutorials/Mine/vbd_energy.cl#L1122): `kdamp = dampingratio[prim] / dt` |
| `mass` | per-point | 质量 (0=固定点) | [L1087](../Tutorials/Mine/vbd_energy.cl#L1087): `if (mass[idx] == 0.0f) return` |
| `pscale` | per-point | 碰撞半径 | [L705-706](../Tutorials/Mine/vbd_energy.cl#L705-L706): `prad = pscale[pts[0]]` |
| `type_hash` | per-prim | 约束类型 (TETARAPNORMVOL, TETFIBERNORM, PIN, DISTANCE) | [L1118](../Tutorials/Mine/vbd_energy.cl#L1118): `type = type_hash[prim]` |

> **Python 对应数据结构** (`VBDSolver` 属性, [solver.py:22-88](../vbd_muscle/solver.py#L22-L88)):
>
> | OpenCL 属性 | Python 属性 | 存储 | 说明 |
> |-------------|-------------|------|------|
> | `restmatrix` | `self.Dm_inv` | `(n_elem, 3, 3)` | 预计算于 [fem.py:25](../vbd_muscle/fem.py#L25) |
> | `restlength` | `self.volumes` | `(n_elem,)` | 预计算于 [fem.py:24](../vbd_muscle/fem.py#L24) |
> | `restvector` | `self.d0` | `(n_elem, 3)` | 纤维方向，[solver.py:50](../vbd_muscle/solver.py#L50) |
> | `stiffness` | `self.mu` | scalar | 剪切模量 |
> | `volumestiffness` | `self.kappa` | scalar | 体积模量 |
> | `fiberstiffness` | `self.sigma0` | scalar | 峰值等长应力 |
> | `fiberscale` | `self.scale`, `self.e0` | scalar | f-l 曲线宽度 / 被动应变参数 |
> | `dampingratio` | `self.damping` | scalar | [solver.py:56](../vbd_muscle/solver.py#L56) |
> | `mass` | `self.masses` | `(n_vert,)` | 集中质量，[fem.py:81-97](../vbd_muscle/fem.py#L81-L97) |
> | — | `self.vertex_elements` | list of list | 顶点→单元邻接，[solver.py:72-75](../vbd_muscle/solver.py#L72-L75) |
> | — | `self.color_groups` | list of arrays | 图着色分组，[solver.py:79](../vbd_muscle/solver.py#L79) |
> | — | `self.fixed_vertices` | set | 固定顶点集合 |
> | — | `self.prescribed_positions` | dict | Dirichlet 边界条件 |

---

## 16. 参考文献

- Smith, Schaefer, Kim. **"Stable Neo-Hookean Flesh Simulation"**, SIGGRAPH 2018
- Kim. **"Stabler Neo-Hookean Simulation: Absolute Eigenvalue Filtering for Projected Newton"**
- Kim, Eberle. **"Dynamic Deformables"**, SIGGRAPH Course
- Choi, Ko. **"Stable but Responsive Cloth"**, SIGGRAPH 2002
- Li et al. **"IPC: Incremental Potential Contact"**, SIGGRAPH 2020
- Ericson. **"Real-Time Collision Detection"**
- Pixar **Dynamic Deformables** 课程中的 `ComputePFPx`
- Chen et al. **"Vertex Block Descent"**, SIGGRAPH 2024
- De Groote et al. **"Evaluation of Direct Collocation Optimal Control Problem Formulations for Solving the Muscle Redundancy Problem"**, 2016
