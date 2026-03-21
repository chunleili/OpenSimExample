
## DeGrooteFregly2016Muscle 详解

> 来源：De Groote et al. (2016) *Annals of Biomedical Engineering* 44(10), 1–15.
> C++ 头文件：`Library/sdk/include/OpenSim/Actuators/DeGrooteFregly2016Muscle.h`
> Python 绑定：`Lib/opensim/actuators.py` (SWIG 自动生成)

### 设计哲学

专为 **Direct Collocation 最优控制**设计的 Hill 型肌肉模型：
- 所有曲线用**解析函数**表达，保证连续可微（C²），适合梯度优化
- 状态变量用**归一化肌腱力**（而非传统纤维长度），提升数值稳定性
- 支持**显式和隐式肌腱动力学**，隐式形式对 Moco 优化更鲁棒
- 是 OpenSim 中**唯一经过 Moco 测试的肌肉模型**

### 结构图

```
                    Hill型肌肉-肌腱单元
    ┌──────────────────────────────────────────────────┐
    │                                                  │
    │  ┌────────────── 肌纤维(Fiber) ──────────────┐   │
    │  │                                           │   │
    │  │  ┌─────────────┐  ┌──────────────────┐    │   │     ┌──────────┐
    │  │  │ 主动力 (CE)  │  │ 被动弹性力 (PE) │    │   │     │          │
    │  │  │             │  │                  │    │   │     │  肌腱    │
    │  │  │ a·f_L·f_V   │  │ f_PE(l̃_M)      │    │   ├─────┤ (Tendon) │──── 骨骼
    │  │  │             │  │                  │    │   │     │          │
    │  │  │  ┌───┐      │  └──────────────────┘    │   │     │ f_T(l̃_T)│
    │  │  │  │ ≈ │      │  ┌──────────────────┐    │   │     │          │
    │  │  │  └───┘      │  │ 阻尼力 (DE)      │    │   │     └──────────┘
    │  │  │  神经激活    │  │ β·ṽ_M·F_iso     │    │   │
    │  │  └─────────────┘  └──────────────────┘    │   │
    │  │                                     ╲     │   │
    │  └──────────────────────────────────── α(羽状角)──┘
    │                                              │
    └──────────────────────────────────────────────────┘
```

### 核心数据结构

| 结构体 | 用途 |
|--------|------|
| `MuscleLengthInfo (mli)` | 纤维长度、肌腱长度、羽状角、力-长度乘子等几何信息 |
| `FiberVelocityInfo (fvi)` | 纤维速度、力-速度乘子、沿肌腱的纤维速度 |
| `MuscleDynamicsInfo (mdi)` | 主动力、被动力、肌腱力、刚度、平衡残差 |
| `MusclePotentialEnergyInfo (mpei)` | 弹性势能（被动纤维 + 肌腱） |

**状态变量**：
- `activation`（激活度，范围 (0, ∞]）
- `normalized_tendon_force`（归一化肌腱力，范围 [0, 5]）

### 激活动力学

将神经兴奋信号 `e` 转换为肌肉激活度 `a`：`da/dt = f(e, a)`

使用 `tanh` 平滑切换激活/去激活时间常数：
- `activation_time_constant` = 0.015s（激活更快）
- `deactivation_time_constant` = 0.060s（去激活较慢）
- `activation_dynamics_smoothing` 控制切换平滑度（推荐值 10）

### 四条特征曲线

#### 曲线 1：主动力-长度曲线 `f_L(l̃_M)`

```python
calcActiveForceLengthMultiplier(normFiberLength)
```

三条类高斯曲线之和，峰值在 `l̃_M = 1.0` 处为 1.0：

```
f_L(l̃) = Σ(i=1..3) b1i * exp(-0.5 * (x̃ - b2i)² / (b3i + b4i·x̃)²)
其中 x̃ = (l̃_M - 1)/scale + 1，scale = active_force_width_scale
```

`active_force_width_scale` ≥ 1.0 可加宽曲线，增强力产生能力而不增大 F_iso。

常数（来自 simtk.org/projects/optcntrlmuscle，经修正使 f_L(1)=1）：
```
b11=0.815, b21=1.055, b31=0.162, b41=0.063
b12=0.433, b22=0.717, b32=-0.030, b42=0.200
b13=0.1,   b23=1.0,   b33=0.354,  b43=0.0
```

#### 曲线 2：力-速度曲线 `f_V(ṽ_M)`（静态方法）

```python
DeGrooteFregly2016Muscle.calcForceVelocityMultiplier(normFiberVelocity)
```

对数型曲线，定义域 [-1, 1]，值域 [0, 1.794]：

```
f_V(ṽ) = d1·ln(d2·ṽ + d3 + √((d2·ṽ + d3)² + 1)) + d4
```

关键点：f_V(-1)=0（最大缩短）, f_V(0)=1（等长）, f_V(1)≈1.794（最大拉长）

反函数：`calcForceVelocityInverseCurve(fvm)` = `(sinh((fvm - d4)/d1) - d3) / d2`

常数（经修正使曲线通过 (-1,0) 和 (0,1)）：
```
d1=-0.3211, d2=-8.149, d3=-0.374, d4=0.8825
```

#### 曲线 3：被动力-长度曲线 `f_PE(l̃_M)`

```python
calcPassiveForceMultiplier(normFiberLength)
```

指数曲线：

```
offset = exp(kPE * (l̃_min - 1) / e0)
f_PE(l̃) = (exp(kPE * (l̃ - 1) / e0) - offset) / (exp(kPE) - offset)
```

- `kPE = 4.0`（指数形状因子，固定）
- `e0 = passive_fiber_strain_at_one_norm_force`（默认 0.6）
- **注意**：在最优纤维长度（l̃=1）处被动力不为零，这与 Muscle 基类的描述不同

#### 曲线 4：肌腱力-长度曲线 `f_T(l̃_T)`

```python
calcTendonForceMultiplier(normTendonLength)
```

```
f_T(l̃_T) = c1 * exp(kT * (l̃_T - c2)) - c3
kT = ln((1 + c3) / c1) / (1 + ε₀ᵀ - c2)
```

- `c1=0.2, c2=1.0, c3=0.2`（OpenSim 修正值，原论文 c2=0.995, c3=0.250）
- `ε₀ᵀ = tendon_strain_at_one_norm_force`（默认 0.049）

反函数：`calcTendonForceLengthInverseCurve(F̃_T)` = `ln((F̃_T + c3)/c1) / kT + c2`

### 纤维力计算

`calcFiberForce()` 计算三个分量：

```
F_fiber = F_iso * [a · f_L(l̃_M) · f_V(ṽ_M)     ← 主动力（CE）
                 + f_PE(l̃_M)                      ← 保守被动力（弹性PE）
                 + β · ṽ_M]                        ← 非保守被动力（阻尼DE）
```

其中 `β = fiber_damping`（默认 0，推荐设非零值改善优化收敛）。

### 肌肉-肌腱平衡方程

几何约束（固定宽度羽状模型）：

```
l_MT = l_T + l_M · cos(α)
sin(α) = w / l_M，其中 w = l_opt · sin(α₀) 为常数（纤维宽度）
```

力平衡（沿肌腱方向）：

```
residual = F̃_T - F_fiber · cos(α) / F_iso = 0
```

`calcEquilibriumResidual()` 的计算链（隐式模式）：

```
给定: l_MT, v_MT, a, F̃_T, dF̃_T/dt
  ↓
calcMuscleLengthInfoHelper()     → 由 F̃_T 反推 l_T，再得 l_M, α, f_L, f_PE
  ↓
calcFiberVelocityInfoHelper()    → 由 dF̃_T/dt 算 v_T，再得 v_M, ṽ_M, f_V
  ↓
calcMuscleDynamicsInfoHelper()   → 组合得到 F_fiber, F_tendon, 残差
  ↓
residual = F̃_T - F_fiber·cosα / F_iso
```

### 显式 vs 隐式模式

| | 显式 (explicit) | 隐式 (implicit) |
|---|---|---|
| **状态变量** | `normalized_tendon_force` | 同左 |
| **导数计算** | ODE: dF̃_T/dt 由力平衡直接算出 | dF̃_T/dt 作为离散变量由优化器提供 |
| **平衡约束** | 自动满足 | 残差 = 0 作为路径约束 |
| **适用场景** | 正向仿真 (Manager) | Moco 最优控制 |
| **优势** | 简单 | 对初始猜测鲁棒 |

隐式模式是论文的 **Formulation 3**，推荐用于优化。

### 刚度计算

串联弹簧等效刚度：

```
K_muscle = (K_fiber_along_tendon × K_tendon) / (K_fiber_along_tendon + K_tendon)
```

其中：
- `K_fiber = F_iso * (a · df_L/dl̃ · f_V + df_PE/dl̃) / l_opt`
- `K_tendon = F_iso / l_slack * df_T/dl̃_T`

### 实用工具方法

```python
# 批量替换模型中的旧肌肉类型
osim.DeGrooteFregly2016Muscle.replaceMuscles(model)

# 导出曲线数据
muscle.printCurvesToSTOFiles("output_dir/")
table = muscle.exportFiberLengthCurvesToTable()
```

### Python 使用示例

```python
import opensim as osim

actu = osim.DeGrooteFregly2016Muscle()
actu.setName("muscle")
actu.set_max_isometric_force(30.0)
actu.set_optimal_fiber_length(0.10)
actu.set_tendon_slack_length(0.05)
actu.set_tendon_strain_at_one_norm_force(0.10)
actu.set_fiber_damping(0.01)
actu.set_tendon_compliance_dynamics_mode("implicit")
actu.set_max_contraction_velocity(10)
actu.set_pennation_angle_at_optimal(0.10)
actu.addNewPathPoint("origin", model.updGround(), osim.Vec3(0))
actu.addNewPathPoint("insertion", body, osim.Vec3(0))
model.addForce(actu)
```

完整示例：`Library/Resources/Code/Python/Moco/exampleHangingMuscle.py`

### 归一化纤维长度/肌腱力的允许范围

```
normalized_fiber_length:   [0.2, 1.8]
normalized_tendon_force:   [0.0, 5.0]
```