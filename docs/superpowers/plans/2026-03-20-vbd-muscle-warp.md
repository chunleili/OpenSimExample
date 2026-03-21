# VBD Muscle Warp Demo Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Single-file `vbd_muscle.py` that ports Houdini's VBD solver to Warp with DeGroote muscle fiber model, demonstrating an iron ball lifted by muscle contraction, with OpenSim comparison plots.

**Architecture:** The file is built incrementally in 6 tasks. Tasks 1-3 build the Warp VBD engine (data types, SNH+Fiber kernels, solver loop). Task 4 adds mesh generation and graph coloring. Task 5 adds the OpenSim comparison model. Task 6 wires the demo main and plotting. Each task produces testable output.

**Tech Stack:** NVIDIA Warp (GPU kernels), NumPy, Matplotlib, OpenSim Python API (optional)

**Key Reference Files:**
- `vbd_muscle/example_vbd.py` — existing Warp VBD with SNH (no fiber), Model/State/Builder pattern
- `vbd_muscle/constitutive.py` — CPU Neo-Hookean + Hill-type fiber PK1
- `vbd_muscle/dgf_curves.py` — DeGroote force-length/velocity curve constants
- `Tutorials/Mine/vbd_energy.cl` — Houdini VBD with fiber + SPD projection
- `Tutorials/Mine/validation_level0_single_muscle.py` — OpenSim model building pattern

**Coordinate System:** Y-up. Muscle along Y-axis. Gravity = (0, -9.81, 0).

---

### Task 1: Warp Type Definitions and Utility Functions

**Files:**
- Create: `vbd_muscle.py` (first ~250 lines)

This task creates the file header, imports, Warp custom types, and low-level utility functions ported from `example_vbd.py` and `vbd_energy.cl`.

- [ ] **Step 1: Create file with imports and DGF constants**

```python
"""VBD Muscle Simulation with Warp — Iron Ball Demo.

Ports Houdini's vbd_energy.cl to NVIDIA Warp with DeGroote-Fregly 2016
muscle fiber model. Demonstrates muscle contraction lifting an iron ball,
with OpenSim comparison.

References:
  - Chen et al., "Vertex Block Descent" (SIGGRAPH 2024)
  - Smith et al., "Stable Neo-Hookean Flesh Simulation" (SIGGRAPH 2018)
  - De Groote et al. (2016), muscle curve formulations
  - Houdini vbd_energy.cl (Side Effects Software)
"""

import warp as wp
import numpy as np
import os
import time

# --------------------------------------------------------------------------- #
#  DGF 2016 curve constants (from OpenSim DeGrooteFregly2016Muscle.h)
# --------------------------------------------------------------------------- #
# Active force-length: 3 Gaussian-like terms
B11, B21, B31, B41 = 0.8150671134243542, 1.055033428970575, 0.162384573599574, 0.063303448465465
B12, B22, B32, B42 = 0.433004984392647, 0.716775413397760, -0.029947116970696, 0.200356847296188
B13, B23, B33, B43 = 0.1, 1.0, 0.353553390593274, 0.0
# Passive force-length
KPE = 4.0
# Force-velocity
D1_FV, D2_FV, D3_FV, D4_FV = -0.3211346127989808, -8.149, -0.374, 0.8825327733249912

wp.init()
```

- [ ] **Step 2: Add Warp custom types and ParticleFlags**

```python
# --------------------------------------------------------------------------- #
#  Warp custom types
# --------------------------------------------------------------------------- #
class ParticleFlags:
    ACTIVE = 1 << 0

class vec9(wp.types.vector(length=9, dtype=wp.float32)):
    pass

class mat99(wp.types.matrix(shape=(9, 9), dtype=wp.float32)):
    pass

@wp.struct
class ParticleForceElementAdjacencyInfo:
    v_adj_tets: wp.array(dtype=int)
    v_adj_tets_offsets: wp.array(dtype=int)
```

- [ ] **Step 3: Add adjacency accessor functions**

Copy from `example_vbd.py:150-157`:

```python
@wp.func
def get_vertex_num_adjacent_tets(adjacency: ParticleForceElementAdjacencyInfo, vertex: wp.int32):
    return (adjacency.v_adj_tets_offsets[vertex + 1] - adjacency.v_adj_tets_offsets[vertex]) >> 1

@wp.func
def get_vertex_adjacent_tet_id_order(adjacency: ParticleForceElementAdjacencyInfo, vertex: wp.int32, tet: wp.int32):
    offset = adjacency.v_adj_tets_offsets[vertex]
    return adjacency.v_adj_tets[offset + tet * 2], adjacency.v_adj_tets[offset + tet * 2 + 1]
```

- [ ] **Step 4: Add cofactor and cofactor derivative functions**

Copy `compute_cofactor` from `example_vbd.py:160-179` and `compute_cofactor_derivative` from `example_vbd.py:348-437`.

- [ ] **Step 5: Add `assemble_tet_vertex_force_and_hessian`**

Copy from `example_vbd.py:441-509`. This is the chain-rule contraction that maps 9×9 F-space Hessian to 3×3 vertex Hessian.

- [ ] **Step 6: Run syntax check**

```bash
cd D:/dev/OpenSimExample/OpenSimExample && uv run python -c "import vbd_muscle_demo"
```

Rename import to match file. Expected: no import errors. (File is `vbd_muscle.py`, so `import vbd_muscle` or just run it.)

Actually since it's a standalone script, just do:
```bash
cd D:/dev/OpenSimExample/OpenSimExample && uv run python -c "exec(open('vbd_muscle.py').read())"
```
Expected: wp.init() succeeds, no syntax errors.

---

### Task 2: DeGroote Fiber Warp Functions + SNH+Fiber Force/Hessian Kernel

**Files:**
- Modify: `vbd_muscle.py` (add ~200 lines after Task 1 code)

This is the core physics — porting Houdini's `SNH_PK1Hessian` + replacing `Fiber_PK1HessianAdd` with DeGroote.

- [ ] **Step 1: Add DGF curve Warp functions**

These are `@wp.func` versions of `dgf_curves.py`:

```python
@wp.func
def gaussian_like(x: float, b1: float, b2: float, b3: float, b4: float) -> float:
    s = b3 + b4 * x
    return b1 * wp.exp(-0.5 * (x - b2) * (x - b2) / (s * s))

@wp.func
def active_force_length(l_norm: float) -> float:
    """f_L(l~) — active force-length multiplier."""
    return (gaussian_like(l_norm, B11, B21, B31, B41)
            + gaussian_like(l_norm, B12, B22, B32, B42)
            + gaussian_like(l_norm, B13, B23, B33, B43))

@wp.func
def passive_force_length(l_norm: float) -> float:
    """f_PE(l~) — passive force-length multiplier."""
    offset = wp.exp(KPE * (0.2 - 1.0) / 0.6)
    denom = wp.exp(KPE) - offset
    exponent = wp.clamp(KPE * (l_norm - 1.0) / 0.6, -50.0, 50.0)
    return (wp.exp(exponent) - offset) / denom
```

Note: Use Warp constant propagation. The `B11` etc. are Python-level constants that Warp will inline.

- [ ] **Step 2: Add the combined SNH + DeGroote fiber force/hessian function**

This is a `@wp.func` that combines `evaluate_volumetric_neo_hookean_force_and_hessian` from `example_vbd.py:512-639` with an added fiber term. The fiber PK1 stress follows `constitutive.py:56-96`:

```python
@wp.func
def evaluate_snh_fiber_force_and_hessian(
    tet_id: int,
    v_order: int,
    pos_prev: wp.array(dtype=wp.vec3),
    pos: wp.array(dtype=wp.vec3),
    tet_indices: wp.array(dtype=wp.int32, ndim=2),
    Dm_inv: wp.mat33,
    mu: float,
    lmbd: float,
    damping: float,
    dt: float,
    fiber_dir: wp.vec3,   # unit fiber direction in reference config
    sigma0: float,        # peak isometric stress (Pa)
    activation: float,    # muscle activation [0, 1]
) -> tuple[wp.vec3, wp.mat33]:
    # --- Get vertices ---
    v0 = pos[tet_indices[tet_id, 0]]
    v1 = pos[tet_indices[tet_id, 1]]
    v2 = pos[tet_indices[tet_id, 2]]
    v3 = pos[tet_indices[tet_id, 3]]

    rest_volume = 1.0 / (wp.determinant(Dm_inv) * 6.0)

    # --- Deformation gradient ---
    Ds = wp.matrix_from_cols(v1 - v0, v2 - v0, v3 - v0)
    F = Ds * Dm_inv

    # --- Flatten F to vec9 (column-major) ---
    f = vec9(F[0,0], F[1,0], F[2,0],
             F[0,1], F[1,1], F[2,1],
             F[0,2], F[1,2], F[2,2])

    # --- SNH energy ---
    J = wp.determinant(F)
    lmbd_safe = wp.sign(lmbd) * wp.max(wp.abs(lmbd), 1e-6)
    alpha = 1.0 + mu / lmbd_safe
    cof = compute_cofactor(F)
    cof_vec = vec9(cof[0,0], cof[1,0], cof[2,0],
                   cof[0,1], cof[1,1], cof[2,1],
                   cof[0,2], cof[1,2], cof[2,2])

    # SNH PK1 (vec9): P = mu*F + lambda*(J-alpha)*cof
    P_vec = rest_volume * (mu * f + lmbd * (J - alpha) * cof_vec)

    # SNH Hessian (9x9): H = mu*I + lambda*outer(cof,cof) + lambda*(J-alpha)*dcof/dF
    H = rest_volume * (
        mu * wp.identity(n=9, dtype=float)
        + lmbd * wp.outer(cof_vec, cof_vec)
        + compute_cofactor_derivative(F, lmbd * (J - alpha))
    )

    # --- DeGroote fiber term ---
    if sigma0 > 0.0:
        Fd0 = F * fiber_dir
        l_tilde = wp.length(Fd0)
        l_tilde = wp.max(l_tilde, 1.0e-8)

        fL = active_force_length(l_tilde)
        fPE = passive_force_length(l_tilde)
        f_total = sigma0 * (activation * fL + fPE)

        # PK1_fiber = (f_total / l_tilde) * outer(Fd0, d0)
        # Flatten to vec9 and add
        scale_fiber = rest_volume * f_total / l_tilde
        # outer(Fd0, d0) flattened column-major
        d0 = fiber_dir
        for col in range(3):
            for row in range(3):
                P_vec[col * 3 + row] = P_vec[col * 3 + row] + scale_fiber * Fd0[row] * d0[col]

        # Fiber Hessian: dPsi/dI5 * kron(A, I3) where A = outer(d0, d0)
        # I5 = dot(Fd0, Fd0) = l_tilde^2
        I5 = l_tilde * l_tilde
        # dPsi/dI5 from chain rule of (f_total/l_tilde) w.r.t. I5
        # Simplified: just use isotropic approximation for Hessian stability
        # H_fiber_ij = scale * A[i//3, j//3] * I3[i%3, j%3]
        dPsidI5 = rest_volume * f_total / (2.0 * l_tilde)
        for ci in range(3):
            for cj in range(3):
                a_ij = d0[ci] * d0[cj]
                for k in range(3):
                    H[ci * 3 + k, cj * 3 + k] = H[ci * 3 + k, cj * 3 + k] + dPsidI5 * a_ij

    # --- Assemble per-vertex ---
    if v_order == 0:
        m = wp.vec3(-(Dm_inv[0,0]+Dm_inv[1,0]+Dm_inv[2,0]),
                    -(Dm_inv[0,1]+Dm_inv[1,1]+Dm_inv[2,1]),
                    -(Dm_inv[0,2]+Dm_inv[1,2]+Dm_inv[2,2]))
    elif v_order == 1:
        m = wp.vec3(Dm_inv[0,0], Dm_inv[0,1], Dm_inv[0,2])
    elif v_order == 2:
        m = wp.vec3(Dm_inv[1,0], Dm_inv[1,1], Dm_inv[1,2])
    else:
        m = wp.vec3(Dm_inv[2,0], Dm_inv[2,1], Dm_inv[2,2])

    force, hessian = assemble_tet_vertex_force_and_hessian(P_vec, H, m[0], m[1], m[2])

    # --- Rayleigh damping (same as example_vbd.py) ---
    if damping > 0.0:
        inv_dt = 1.0 / dt
        v0p = pos_prev[tet_indices[tet_id, 0]]
        v1p = pos_prev[tet_indices[tet_id, 1]]
        v2p = pos_prev[tet_indices[tet_id, 2]]
        v3p = pos_prev[tet_indices[tet_id, 3]]
        Ds_dot = wp.matrix_from_cols(
            (v1 - v1p) - (v0 - v0p),
            (v2 - v2p) - (v0 - v0p),
            (v3 - v3p) - (v0 - v0p)) * inv_dt
        F_dot = Ds_dot * Dm_inv
        f_dot = vec9(F_dot[0,0], F_dot[1,0], F_dot[2,0],
                     F_dot[0,1], F_dot[1,1], F_dot[2,1],
                     F_dot[0,2], F_dot[1,2], F_dot[2,2])
        P_damp = damping * (H * f_dot)
        f_damp = wp.vec3(
            -(P_damp[0]*m[0] + P_damp[3]*m[1] + P_damp[6]*m[2]),
            -(P_damp[1]*m[0] + P_damp[4]*m[1] + P_damp[7]*m[2]),
            -(P_damp[2]*m[0] + P_damp[5]*m[1] + P_damp[8]*m[2]))
        force = force + f_damp
        hessian = hessian * (1.0 + damping * inv_dt)

    return force, hessian
```

**Key difference from example_vbd.py:** The `sigma0 > 0` block adds DeGroote fiber PK1 and Hessian to the SNH terms. The fiber stress formula is `σ₀/λ·[a·f_L(λ)+f_PE(λ)]` from `constitutive.py:56-96`.

- [ ] **Step 3: Run syntax check**

```bash
cd D:/dev/OpenSimExample/OpenSimExample && uv run python -c "exec(open('vbd_muscle.py').read())"
```
Expected: compiles without error.

---

### Task 3: VBD Solver Kernels and Solver Class

**Files:**
- Modify: `vbd_muscle.py` (add ~300 lines)

Port the solver loop from `example_vbd.py` (forward_step, solve_elasticity, apply_displacements, update_velocity) and wrap in a clean solver class.

- [ ] **Step 1: Add forward_step kernel**

Copy from `example_vbd.py:730-755`, unchanged.

- [ ] **Step 2: Add solve_elasticity kernel (modified for fiber)**

Based on `example_vbd.py:644-714`, but calls `evaluate_snh_fiber_force_and_hessian` instead of `evaluate_volumetric_neo_hookean_force_and_hessian`, and passes fiber_dir + sigma0 + activation:

```python
@wp.kernel
def solve_elasticity(
    dt: float,
    particle_ids_in_color: wp.array(dtype=wp.int32),
    pos_prev: wp.array(dtype=wp.vec3),
    pos: wp.array(dtype=wp.vec3),
    mass: wp.array(dtype=float),
    inertia: wp.array(dtype=wp.vec3),
    particle_flags: wp.array(dtype=wp.int32),
    tet_indices: wp.array(dtype=wp.int32, ndim=2),
    tet_poses: wp.array(dtype=wp.mat33),
    tet_materials: wp.array(dtype=float, ndim=2),
    tet_fiber_dirs: wp.array(dtype=wp.vec3),  # NEW
    tet_sigma0: wp.array(dtype=float),        # NEW
    activation: float,                         # NEW: scalar activation
    particle_adjacency: ParticleForceElementAdjacencyInfo,
    particle_displacements: wp.array(dtype=wp.vec3),
):
    t_id = wp.tid()
    particle_index = particle_ids_in_color[t_id]

    if not particle_flags[particle_index] & ParticleFlags.ACTIVE or mass[particle_index] == 0:
        particle_displacements[particle_index] = wp.vec3(0.0)
        return

    dt_sqr_reciprocal = 1.0 / (dt * dt)
    f = mass[particle_index] * (inertia[particle_index] - pos[particle_index]) * dt_sqr_reciprocal
    h = mass[particle_index] * dt_sqr_reciprocal * wp.identity(n=3, dtype=float)

    if tet_indices:
        num_adj_tets = get_vertex_num_adjacent_tets(particle_adjacency, particle_index)
        for adj_tet_counter in range(num_adj_tets):
            nei_tet_index, vertex_order = get_vertex_adjacent_tet_id_order(
                particle_adjacency, particle_index, adj_tet_counter)
            if tet_materials[nei_tet_index, 0] > 0.0 or tet_materials[nei_tet_index, 1] > 0.0:
                f_tet, h_tet = evaluate_snh_fiber_force_and_hessian(
                    nei_tet_index, vertex_order,
                    pos_prev, pos, tet_indices,
                    tet_poses[nei_tet_index],
                    tet_materials[nei_tet_index, 0],
                    tet_materials[nei_tet_index, 1],
                    tet_materials[nei_tet_index, 2],
                    dt,
                    tet_fiber_dirs[nei_tet_index],
                    tet_sigma0[nei_tet_index],
                    activation)
                f += f_tet
                h += h_tet

    if wp.abs(wp.determinant(h)) > 1e-8:
        particle_displacements[particle_index] = wp.inverse(h) * f
```

- [ ] **Step 3: Add apply_particle_displacements and update_velocity kernels**

Copy from `example_vbd.py:718-834`.

- [ ] **Step 4: Add Model and State classes**

Simplified from `example_vbd.py:31-58`. Model holds all simulation data; State holds per-timestep q/qd.

- [ ] **Step 5: Add ModelBuilder class**

Simplified from `example_vbd.py:1024-1143`. Key methods: `add_particle`, `add_tetrahedron`, `finalize`. The `finalize` method also creates `tet_fiber_dirs` and `tet_sigma0` arrays.

- [ ] **Step 6: Add adjacency builder**

Copy `_build_adjacency` from `example_vbd.py:1095-1128`.

- [ ] **Step 7: Add graph coloring function**

Simple greedy coloring (inline from `coloring.py`):

```python
def build_greedy_coloring(model, tet_indices_list):
    n = model.particle_count
    adj = [set() for _ in range(n)]
    for tet in tet_indices_list:
        for i in range(4):
            for j in range(i+1, 4):
                adj[tet[i]].add(tet[j])
                adj[tet[j]].add(tet[i])
    colors = [-1] * n
    for v in range(n):
        used = {colors[u] for u in adj[v] if colors[u] >= 0}
        c = 0
        while c in used:
            c += 1
        colors[v] = c
    n_colors = max(colors) + 1
    groups = [[] for _ in range(n_colors)]
    for v, c in enumerate(colors):
        groups[c].append(v)
    model.particle_color_groups = [
        wp.array(g, dtype=wp.int32, device=model.device) for g in groups]
    print(f"Greedy coloring: {n} vertices -> {n_colors} colors")
```

- [ ] **Step 8: Add SolverVBD class**

```python
class SolverVBD:
    def __init__(self, model, iterations=20):
        self.model = model
        self.iterations = iterations

    def step(self, state_in, state_out, dt, activation=0.0):
        model = self.model
        # Forward step (inertial prediction)
        wp.launch(forward_step, dim=model.particle_count,
                  inputs=[dt, model.gravity, model.particle_q_prev,
                          state_in.particle_q, state_in.particle_qd,
                          model.particle_inv_mass, state_in.particle_f,
                          model.particle_flags],
                  outputs=[model.inertia, model.particle_displacements],
                  device=model.device)

        # VBD iterations
        for _ in range(self.iterations):
            for color_group in model.particle_color_groups:
                wp.launch(solve_elasticity, dim=color_group.size,
                          inputs=[dt, color_group, model.particle_q_prev,
                                  state_in.particle_q, model.particle_mass,
                                  model.inertia, model.particle_flags,
                                  model.tet_indices, model.tet_poses,
                                  model.tet_materials,
                                  model.tet_fiber_dirs, model.tet_sigma0,
                                  activation, model.particle_adjacency],
                          outputs=[model.particle_displacements],
                          device=model.device)
                wp.launch(apply_particle_displacements, dim=color_group.size,
                          inputs=[color_group, state_in.particle_q,
                                  model.particle_displacements],
                          device=model.device)

        wp.copy(state_out.particle_q, state_in.particle_q)

        # Update velocity
        wp.launch(update_velocity, dim=model.particle_count,
                  inputs=[dt, model.particle_q_prev, state_out.particle_q,
                          state_out.particle_qd],
                  device=model.device)
```

- [ ] **Step 9: Smoke test — gravity-only beam**

Add a temporary `if __name__ == "__main__"` block that creates a simple 2×2×8 beam fixed at top, no fiber (sigma0=0), runs 10 steps, prints bottom Y position. Expected: beam drops under gravity.

```bash
cd D:/dev/OpenSimExample/OpenSimExample && uv run python vbd_muscle.py
```

---

### Task 4: Cylinder Mesh Generation and Iron Ball Setup

**Files:**
- Modify: `vbd_muscle.py` (add ~120 lines, replace temporary main)

- [ ] **Step 1: Add cylinder mesh generator**

Inline from `mesh.py:generate_cylinder_mesh`, adapted for Y-up (muscle axis along Y):

```python
def generate_cylinder_mesh_y(length, radius, n_axial=10, n_radial=2, n_circ=8):
    """Generate cylinder tet mesh along Y-axis.
    Returns (nodes, tets) where nodes is (N,3) and tets is (M,4).
    """
    # ... (adapted from mesh.py, swapping Z→Y axis)
```

- [ ] **Step 2: Add `add_soft_cylinder` to ModelBuilder**

```python
def add_soft_cylinder(self, length, radius, n_axial, n_radial, n_circ,
                      mu, lmbd, k_damp, sigma0, density,
                      fix_top=True, ball_mass=0.0, ball_vertices=None):
    """Add a cylinder muscle mesh. Fiber direction = Y-axis.
    fix_top: fix vertices at y >= length - epsilon
    ball_mass: extra mass distributed to bottom vertices (y <= epsilon)
    Returns: (top_vertex_ids, bottom_vertex_ids)
    """
```

This method:
1. Calls `generate_cylinder_mesh_y` to get nodes/tets
2. Adds particles (mass=0 for top if fix_top)
3. Adds tetrahedra with fiber_dir = (0, 1, 0) and sigma0
4. Distributes ball_mass to bottom vertices
5. Returns top/bottom vertex indices for later use

- [ ] **Step 3: Test cylinder mesh generation**

```bash
cd D:/dev/OpenSimExample/OpenSimExample && uv run python -c "
from vbd_muscle import generate_cylinder_mesh_y
nodes, tets = generate_cylinder_mesh_y(0.30, 0.01, 10, 2, 8)
print(f'nodes: {nodes.shape}, tets: {tets.shape}')
print(f'Y range: [{nodes[:,1].min():.3f}, {nodes[:,1].max():.3f}]')
"
```
Expected: ~200-500 nodes, ~500-2000 tets, Y range [0, 0.3].

---

### Task 5: OpenSim Comparison Model

**Files:**
- Modify: `vbd_muscle.py` (add ~150 lines)

- [ ] **Step 1: Add OpenSim model builder function**

Based on `validation_level0_single_muscle.py:47-80`, adapted for the iron ball scenario:

```python
def build_opensim_model(muscle_length, ball_mass, muscle_params):
    """Build OpenSim 1-DOF slider model with DeGrooteFregly2016Muscle.

    Returns (model, coord_name, muscle_name) or None if opensim not available.
    """
    try:
        import opensim as osim
    except ImportError:
        print("OpenSim not available, skipping comparison")
        return None

    model = osim.Model()
    model.setName("iron_ball_muscle")
    model.set_gravity(osim.Vec3(0, -9.81, 0))  # Y-up

    # Body = iron ball
    body = osim.Body("ball", ball_mass, osim.Vec3(0), osim.Inertia(0.001))
    model.addBody(body)

    # SliderJoint along Y (vertical)
    joint = osim.SliderJoint("slider", model.getGround(),
                             osim.Vec3(0, muscle_length, 0), osim.Vec3(0),
                             body, osim.Vec3(0), osim.Vec3(0))
    coord = joint.updCoordinate()
    coord.setName("height")
    coord.setDefaultValue(0.0)  # starts at muscle_length
    coord.setRangeMin(-muscle_length)
    coord.setRangeMax(muscle_length)
    model.addJoint(joint)

    # Muscle
    muscle = osim.DeGrooteFregly2016Muscle()
    muscle.setName("muscle")
    muscle.set_max_isometric_force(muscle_params["max_isometric_force"])
    muscle.set_optimal_fiber_length(muscle_params["optimal_fiber_length"])
    muscle.set_tendon_slack_length(muscle_params["tendon_slack_length"])
    muscle.set_pennation_angle_at_optimal(0.0)
    muscle.set_fiber_damping(muscle_params.get("fiber_damping", 0.01))
    muscle.set_max_contraction_velocity(muscle_params.get("max_contraction_velocity", 10.0))
    muscle.set_ignore_activation_dynamics(False)
    muscle.set_ignore_tendon_compliance(True)

    # Path: ground origin (ceiling) to ball
    muscle.addNewPathPoint("origin", model.updGround(),
                           osim.Vec3(0, muscle_length, 0))
    muscle.addNewPathPoint("insertion", body, osim.Vec3(0))
    model.addForce(muscle)

    model.finalizeConnections()
    return model, "height", "muscle"
```

- [ ] **Step 2: Add OpenSim forward simulation function**

```python
def run_opensim_forward(model, coord_name, muscle_name,
                        excitation_func, t_end, dt=0.001):
    """Run OpenSim forward simulation with prescribed excitation.

    excitation_func: callable(t) -> float in [0, 1]
    Returns: (times, positions, forces)
    """
    import opensim as osim

    # Add prescribed controller for excitation
    controller = osim.PrescribedController()
    controller.addActuator(model.getComponent(f"/forceset/muscle"))

    # Build piecewise linear excitation
    n_points = int(t_end / dt) + 1
    times_ctrl = np.linspace(0, t_end, n_points)
    func = osim.PiecewiseLinearFunction()
    for t in times_ctrl:
        func.addPoint(t, excitation_func(t))
    controller.prescribeControlForActuator("muscle", func)
    model.addController(controller)

    model.finalizeConnections()
    state = model.initSystem()

    # Forward simulation
    manager = osim.Manager(model)
    manager.setIntegratorAccuracy(1e-6)
    manager.initialize(state)

    times, positions, forces = [], [], []
    state = manager.getState()

    n_steps = int(t_end / dt)
    for i in range(n_steps + 1):
        t = i * dt
        state = manager.integrate(t)
        model.realizeReport(state)

        coord = model.getCoordinateSet().get(coord_name)
        pos = coord.getValue(state)

        muscle = osim.DeGrooteFregly2016Muscle.safeDownCast(
            model.getForceSet().get(muscle_name))
        force = muscle.getActuation(state)

        times.append(t)
        positions.append(pos)
        forces.append(force)

    return np.array(times), np.array(positions), np.array(forces)
```

- [ ] **Step 3: Test OpenSim model builds**

```bash
cd D:/dev/OpenSimExample/OpenSimExample && uv run python -c "
from vbd_muscle import build_opensim_model
result = build_opensim_model(0.30, 0.5, {
    'max_isometric_force': 1000.0,
    'optimal_fiber_length': 0.10,
    'tendon_slack_length': 0.20,
})
if result: print('OpenSim model built successfully')
"
```

---

### Task 6: Demo Main — Iron Ball Simulation + Comparison Plots

**Files:**
- Modify: `vbd_muscle.py` (add ~200 lines, replace temp main)

- [ ] **Step 1: Add activation dynamics function**

Inline from `activation.py`:

```python
def activation_dynamics_step(excitation, activation, dt,
                             tau_a=0.015, tau_d=0.060):
    """One implicit Euler step of activation dynamics."""
    tau = tau_a + (tau_d - tau_a) * 0.5 * (1.0 - np.tanh(10.0 * (excitation - activation)))
    a_new = (activation + dt * excitation / tau) / (1.0 + dt / tau)
    return np.clip(a_new, 0.0, 1.0)
```

- [ ] **Step 2: Add the main demo function**

```python
def run_demo(device="cuda:0"):
    """Iron ball demo: muscle contraction lifts a hanging ball."""

    # --- Parameters ---
    muscle_length = 0.30     # m (optimal_fiber + tendon_slack)
    muscle_radius = 0.01     # m
    ball_mass = 0.5          # kg
    sigma0 = 300_000.0       # Pa (peak isometric stress)
    mu = 5_000.0             # Pa (shear modulus)
    lmbd = 500_000.0         # Pa (bulk modulus, ~100*mu)
    k_damp = 0.01
    density = 1060.0         # kg/m^3
    dt = 1.0 / 1000.0        # 1ms
    n_iterations = 20
    t_end = 0.5              # s
    n_steps = int(t_end / dt)

    # Excitation: ramp 0→1 over 0.1s, then hold
    def excitation_func(t):
        return min(t / 0.1, 1.0)

    # --- Build VBD model ---
    builder = ModelBuilder()
    top_ids, bot_ids = builder.add_soft_cylinder(
        length=muscle_length, radius=muscle_radius,
        n_axial=10, n_radial=2, n_circ=8,
        mu=mu, lmbd=lmbd, k_damp=k_damp, sigma0=sigma0,
        density=density, fix_top=True, ball_mass=ball_mass)

    model = builder.finalize(device=device)
    build_greedy_coloring(model, builder.tet_indices)

    solver = SolverVBD(model, iterations=n_iterations)
    state_in = model.state()
    state_out = model.state()

    # --- Run VBD simulation ---
    vbd_times = []
    vbd_ball_y = []
    vbd_forces = []
    activation = 0.0

    print(f"=== VBD Muscle Simulation ===")
    print(f"  particles: {model.particle_count}")
    print(f"  colors:    {len(model.particle_color_groups)}")
    print(f"  dt={dt}, steps={n_steps}, iterations={n_iterations}")

    for step in range(n_steps):
        t = step * dt
        excitation = excitation_func(t)
        activation = activation_dynamics_step(excitation, activation, dt)

        solver.step(state_in, state_out, dt, activation)
        state_in, state_out = state_out, state_in

        # Record ball position (average Y of bottom vertices)
        pos = state_in.particle_q.numpy()
        ball_y = np.mean(pos[bot_ids, 1])
        vbd_times.append(t)
        vbd_ball_y.append(ball_y)

        # Estimate muscle force from bottom vertex positions
        # F = m*a ≈ m*(ball_y - ball_y_prev)/dt^2 + m*g
        # Simpler: record ball_y and derive force later

        if (step + 1) % 100 == 0:
            print(f"  step {step+1}/{n_steps} | t={t:.3f}s | "
                  f"activation={activation:.3f} | ball_y={ball_y:.4f}m")

    vbd_times = np.array(vbd_times)
    vbd_ball_y = np.array(vbd_ball_y)

    # --- Run OpenSim comparison ---
    osim_result = build_opensim_model(muscle_length, ball_mass, {
        "max_isometric_force": 1000.0,
        "optimal_fiber_length": 0.10,
        "tendon_slack_length": 0.20,
        "fiber_damping": 0.01,
        "max_contraction_velocity": 10.0,
    })

    osim_times, osim_pos, osim_forces = None, None, None
    if osim_result is not None:
        osim_model, coord_name, muscle_name = osim_result
        osim_times, osim_pos, osim_forces = run_opensim_forward(
            osim_model, coord_name, muscle_name, excitation_func, t_end, dt)
        # Convert OpenSim coordinate to absolute Y
        osim_ball_y = muscle_length + osim_pos  # coord=0 means at muscle_length

    # --- Plot ---
    plot_results(vbd_times, vbd_ball_y, osim_times, osim_ball_y if osim_result else None,
                 osim_times, osim_forces if osim_result else None)
```

- [ ] **Step 3: Add plotting function**

```python
def plot_results(vbd_t, vbd_y, osim_t=None, osim_y=None,
                 osim_t_f=None, osim_force=None):
    """Generate comparison plots."""
    import matplotlib.pyplot as plt
    os.makedirs("output", exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Ball position vs time
    ax = axes[0]
    ax.plot(vbd_t, vbd_y, 'b-', label='VBD (Warp)', linewidth=2)
    if osim_t is not None and osim_y is not None:
        ax.plot(osim_t, osim_y, 'r--', label='OpenSim', linewidth=2)
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Ball Y Position (m)')
    ax.set_title('Ball Position vs Time')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Force-length curve (static)
    ax = axes[1]
    l_norm = np.linspace(0.4, 1.8, 200)
    from vbd_muscle import active_force_length as afl_np, passive_force_length as pfl_np
    # Use numpy versions of DGF curves for plotting
    fL = np.array([_afl_np(l) for l in l_norm])
    fPE = np.array([_pfl_np(l) for l in l_norm])
    ax.plot(l_norm, fL, 'b-', label='Active f_L (DGF)', linewidth=2)
    ax.plot(l_norm, fPE, 'r-', label='Passive f_PE (DGF)', linewidth=2)
    ax.plot(l_norm, fL + fPE, 'k--', label='Total (a=1)', linewidth=1)
    ax.set_xlabel('Normalized Fiber Length')
    ax.set_ylabel('Normalized Force')
    ax.set_title('Force-Length Curves (DeGroote 2016)')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("output/vbd_muscle_demo.png", dpi=150)
    plt.show()
    print("Saved output/vbd_muscle_demo.png")
```

We need numpy versions of the DGF curves for plotting. Add these helper functions near the top:

```python
def _gaussian_like_np(x, b1, b2, b3, b4):
    s = b3 + b4 * x
    return b1 * np.exp(-0.5 * (x - b2)**2 / (s**2 + 1e-30))

def _afl_np(l_norm):
    return (_gaussian_like_np(l_norm, B11, B21, B31, B41)
            + _gaussian_like_np(l_norm, B12, B22, B32, B42)
            + _gaussian_like_np(l_norm, B13, B23, B33, B43))

def _pfl_np(l_norm):
    offset = np.exp(KPE * (0.2 - 1.0) / 0.6)
    denom = np.exp(KPE) - offset
    exponent = np.clip(KPE * (l_norm - 1.0) / 0.6, -50.0, 50.0)
    return (np.exp(exponent) - offset) / denom
```

- [ ] **Step 4: Add `if __name__ == "__main__"` entry point**

```python
if __name__ == "__main__":
    run_demo(device="cuda:0")
```

- [ ] **Step 5: Run the full demo**

```bash
cd D:/dev/OpenSimExample/OpenSimExample && uv run python vbd_muscle.py
```

Expected output:
- Console prints step progress with ball_y decreasing then being pulled up
- `output/vbd_muscle_demo.png` with two subplots
- If OpenSim available: comparison curves overlaid

- [ ] **Step 6: Commit**

```bash
git add vbd_muscle.py
git commit -m "Add VBD muscle Warp demo: SNH + DeGroote fiber, iron ball scenario with OpenSim comparison"
```
