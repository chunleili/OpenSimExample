# Force-Velocity Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add DeGroote-Fregly 2016 force-velocity (fV) to the VBD muscle kernel using finite-difference fiber velocity, increase solver iterations, and run comparison experiments against OpenSim.

**Architecture:** Add a Warp `force_velocity_wp` function and a `snapshot_fiber_lengths` kernel to `vbd_muscle.py`. Thread `tet_fiber_length_prev` array and `v_max` through the existing `solve_elasticity` → `evaluate_snh_fiber_force_and_hessian` call chain. Update `demo.py` with fV-aware fiber extraction, labeled multi-run experiments, and per-run output files.

**Tech Stack:** Python, NVIDIA Warp (GPU compute), NumPy, matplotlib

**Spec:** `docs/superpowers/specs/2026-03-23-force-velocity-design.md`

---

### Task 1: Add `force_velocity_wp` Warp function

**Files:**
- Modify: `vbd_muscle/vbd_muscle.py:251` (after `passive_force_length_wp`, before `evaluate_snh_fiber_force_and_hessian`)

- [ ] **Step 1: Add the Warp function**

Insert after the `passive_force_length_wp` function (after line 251), before the `evaluate_snh_fiber_force_and_hessian` function:

```python
@wp.func
def force_velocity_wp(v_norm: float) -> float:
    v_clamped = wp.clamp(v_norm, -1.0, 1.0)
    inner = d2_fv * v_clamped + d3_fv
    return d1_fv * wp.log(inner + wp.sqrt(inner * inner + 1.0)) + d4_fv
```

- [ ] **Step 2: Verify fV curve values (existing tests already cover this)**

The existing `test_dgf_values()` in `tests/test_phase1.py` already tests `fV(0)≈1.0`, `fV(-1)≈0`, and `fV(1)≈1.794`. No new NumPy test is needed. The `force_velocity_wp` Warp function uses the same `d1_fv..d4_fv` module-scope constants as the NumPy version (captured at JIT compile time, same pattern as `b11..KPE` used by `active_force_length_wp`). Verify by running existing tests.

- [ ] **Step 3: Run tests**

Run: `uv run python tests/test_phase1.py`
Expected: All existing tests PASS (fV curve values verified by `test_dgf_values`).

- [ ] **Step 4: Commit**

```bash
git add vbd_muscle/vbd_muscle.py
git commit -m "Add force_velocity_wp Warp function"
```

---

### Task 2: Add `snapshot_fiber_lengths` kernel and `tet_fiber_length_prev` storage

**Files:**
- Modify: `vbd_muscle/vbd_muscle.py:497` (after `apply_particle_displacements` kernel, before `update_velocity`)
- Modify: `vbd_muscle/vbd_muscle.py:588-599` (`ModelBuilder.finalize`, tet storage block)

- [ ] **Step 1: Add the `snapshot_fiber_lengths` kernel**

Insert after `apply_particle_displacements` (after line 495):

```python
@wp.kernel
def snapshot_fiber_lengths(
    pos: wp.array(dtype=wp.vec3),
    tet_indices: wp.array(dtype=wp.int32, ndim=2),
    tet_poses: wp.array(dtype=wp.mat33),
    tet_fiber_dirs: wp.array(dtype=wp.vec3),
    fiber_length_out: wp.array(dtype=float),
):
    tet_id = wp.tid()
    v0 = pos[tet_indices[tet_id, 0]]
    v1 = pos[tet_indices[tet_id, 1]]
    v2 = pos[tet_indices[tet_id, 2]]
    v3 = pos[tet_indices[tet_id, 3]]
    Ds = wp.matrix_from_cols(v1 - v0, v2 - v0, v3 - v0)
    F = Ds * tet_poses[tet_id]
    Fd0 = F * tet_fiber_dirs[tet_id]
    fiber_length_out[tet_id] = wp.max(wp.length(Fd0), 1.0e-8)
```

- [ ] **Step 2: Add `tet_fiber_length_prev` to `ModelBuilder.finalize`**

In `finalize()`, after line 593 (`m.tet_sigma0 = ...`), add:

```python
            # Compute initial fiber lengths from rest positions
            n_tets = len(self.tet_indices)
            init_fl = np.ones(n_tets, dtype=np.float32)
            pos_np = np.array(self.particle_q)
            for e in range(n_tets):
                i, j, k, l = self.tet_indices[e]
                Ds = np.column_stack([pos_np[j] - pos_np[i], pos_np[k] - pos_np[i], pos_np[l] - pos_np[i]])
                F = Ds @ np.array(self.tet_poses[e])
                d0 = np.array(self.tet_fiber_dirs[e])
                init_fl[e] = max(np.linalg.norm(F @ d0), 1e-8)
            m.tet_fiber_length_prev = wp.array(init_fl, dtype=wp.float32, device=device)
```

In the `else` branch (line 595-599), add:

```python
            m.tet_fiber_length_prev = None
```

- [ ] **Step 3: Run demo to verify no crash**

Run: `uv run python -m vbd_muscle 2>&1 | head -10`
Expected: No crash, prints first few lines of VBD output (the kernel isn't called yet, just verifying storage is created).

- [ ] **Step 4: Commit**

```bash
git add vbd_muscle/vbd_muscle.py
git commit -m "Add snapshot_fiber_lengths kernel and tet_fiber_length_prev storage"
```

---

### Task 3: Thread fV through `evaluate_snh_fiber_force_and_hessian` and `solve_elasticity`

**Files:**
- Modify: `vbd_muscle/vbd_muscle.py:253-268` (`evaluate_snh_fiber_force_and_hessian` signature)
- Modify: `vbd_muscle/vbd_muscle.py:308-317` (fiber force computation)
- Modify: `vbd_muscle/vbd_muscle.py:420-439` (`solve_elasticity` signature)
- Modify: `vbd_muscle/vbd_muscle.py:460-474` (`solve_elasticity` call to `evaluate_snh_fiber_force_and_hessian`)

- [ ] **Step 1: Update `evaluate_snh_fiber_force_and_hessian` signature**

Add two parameters after `activation: float`:

```python
    fiber_length_prev: wp.array(dtype=float),
    v_max: float,
```

- [ ] **Step 2: Update fiber force computation (line 308-317)**

Replace the fiber force block:

```python
    # ============ Fiber contribution ============
    if sigma0 > 0.0:
        # Fd0 = F * fiber_dir
        Fd0 = F * fiber_dir
        l_tilde = wp.length(Fd0)
        l_tilde = wp.max(l_tilde, 1.0e-8)

        fL = active_force_length_wp(l_tilde)
        fPE = passive_force_length_wp(l_tilde)

        # Force-velocity from finite-difference
        l_prev = fiber_length_prev[tet_id]
        v_norm = wp.clamp((l_tilde - l_prev) / (dt * v_max), -1.0, 1.0)
        fV = force_velocity_wp(v_norm)

        f_total = sigma0 * (activation * fL * fV + fPE)
```

The rest of the fiber block (PK1 stress and Hessian from lines 319-340) stays the same — they already use `f_total`.

- [ ] **Step 3: Update `solve_elasticity` kernel signature**

Add two parameters after `activation: float` (before the `# output` comment):

```python
    fiber_length_prev: wp.array(dtype=float),
    v_max: float,
```

- [ ] **Step 4: Update the call to `evaluate_snh_fiber_force_and_hessian` inside `solve_elasticity`**

Add the two new arguments at the end of the call (after `activation,`):

```python
                    fiber_length_prev,
                    v_max,
```

- [ ] **Step 5: Commit**

```bash
git add vbd_muscle/vbd_muscle.py
git commit -m "Thread force-velocity through solve_elasticity and fiber force computation"
```

---

### Task 4: Update `SolverVBD.step()` to snapshot and pass fV data

**Files:**
- Modify: `vbd_muscle/vbd_muscle.py:739` (`SolverVBD.step` signature)
- Modify: `vbd_muscle/vbd_muscle.py:742-758` (add snapshot launch before forward_step)
- Modify: `vbd_muscle/vbd_muscle.py:769-785` (pass new args to solve_elasticity)

- [ ] **Step 1: Update `step()` signature**

```python
    def step(self, state_in: State, state_out: State, dt: float,
             activation: float = 0.0, v_max: float = 10.0):
```

- [ ] **Step 2: Add snapshot launch before forward_step**

Insert before the `# Forward step` comment:

```python
        # Snapshot fiber lengths for force-velocity
        if model.tet_fiber_length_prev is not None:
            n_tets = model.tet_indices.shape[0]
            wp.launch(
                kernel=snapshot_fiber_lengths,
                dim=n_tets,
                inputs=[
                    state_in.particle_q,
                    model.tet_indices,
                    model.tet_poses,
                    model.tet_fiber_dirs,
                ],
                outputs=[model.tet_fiber_length_prev],
                device=model.device,
            )
```

- [ ] **Step 3: Update solve_elasticity launch inputs**

Add after the `activation,` line in the inputs list:

```python
                        model.tet_fiber_length_prev,
                        v_max,
```

- [ ] **Step 4: Run the demo end-to-end**

Run: `uv run python -m vbd_muscle 2>&1 | head -25`
Expected: Runs without error. Output values should differ from before (fV now active — fiber forces reduced during shortening).

- [ ] **Step 5: Run existing tests**

Run: `uv run python tests/test_phase1.py`
Expected: All PASS.

- [ ] **Step 6: Commit**

```bash
git add vbd_muscle/vbd_muscle.py
git commit -m "Wire force-velocity into SolverVBD.step with fiber length snapshot"
```

---

### Task 5: Update `demo.py` — fV in fiber data, labeled outputs, increased iterations

**Files:**
- Modify: `vbd_muscle/demo.py:10-14` (import `force_velocity`)
- Modify: `vbd_muscle/demo.py:28-59` (`compute_vbd_fiber_data` — add fV)
- Modify: `vbd_muscle/demo.py:66-200` (`plot_results` — add label param, fV subplot data, labeled filenames)
- Modify: `vbd_muscle/demo.py:207-339` (`run_demo` — label param, iterations=50, v_max, l_prev tracking, 3 experiment runs)

- [ ] **Step 1: Add `force_velocity` to imports**

In the import block (line 10-14), add `force_velocity` to the import list:

```python
from .vbd_muscle import (
    _afl_np, _pfl_np,
    ModelBuilder, SolverVBD, build_mcs_coloring,
    activation_dynamics,
    force_velocity,
)
```

- [ ] **Step 2: Update `compute_vbd_fiber_data` to accept `l_prev_mean` and return fV**

New signature:

```python
def compute_vbd_fiber_data(pos_np, tet_indices_np, tet_poses_np, fiber_dirs_np,
                           activation, dt=0.001, v_max=10.0, l_prev_mean=None):
```

After computing `stretches`, `f_active`, `f_passive` (line 48-50), before the return dict, add:

```python
    l_mean = float(stretches.mean())
    if l_prev_mean is not None and dt > 0:
        v_mean = (l_mean - l_prev_mean) / (dt * v_max)
        fv = float(force_velocity(np.clip(v_mean, -1.0, 1.0)))
    else:
        fv = 1.0  # isometric assumption for first sample
```

Update the return dict to include `'f_velocity': fv` and use the computed `l_mean`.

- [ ] **Step 3: Update `plot_results` — add `label` parameter and fV data**

New signature:

```python
def plot_results(vbd_t, vbd_y, vbd_fiber, osim_data=None, label="default"):
```

Extract fV array:

```python
    vbd_fv = np.array([d['f_velocity'] for d in vbd_fiber])
```

Add fV line to the force-vs-time subplot (axes[1,1]):

```python
    ax.plot(vbd_t, vbd_fv, "b:", linewidth=1.0, alpha=0.8, label="VBD f_V")
```

Update all output filenames to use label:

```python
    fig.savefig(f"output/vbd_muscle_demo_{label}.png", dpi=150)
    vbd_csv = f"output/vbd_muscle_demo_{label}_vbd.csv"
    osim_csv = f"output/vbd_muscle_demo_{label}_opensim.csv"
```

Add `f_velocity` column to VBD CSV header and rows.

- [ ] **Step 4: Update `run_demo` — label, iterations, fV tracking, multi-experiment**

New signature:

```python
def run_demo(device="cuda:0", label="default", mu=5_000.0, lmbd=500_000.0,
             t_end=0.5, excitation_ramp=0.1, n_iterations=50, osim_data=None):
```

Key changes inside `run_demo`:
- Use `mu`, `lmbd`, `t_end`, `excitation_ramp` from params instead of hardcoded values
- `excitation_func = lambda t: min(t / excitation_ramp, 1.0)`
- `solver = SolverVBD(model, iterations=n_iterations)`
- Track `l_prev_mean` every step (not just when fiber data is sampled): compute mean fiber stretch from `pos_np` each step via a lightweight mean-stretch helper, so that `l_prev_mean` reflects the true 1-step-old value when `compute_vbd_fiber_data` is called. This avoids a 5x velocity overestimate from the 5-step sampling interval.
- Pass `v_max=10.0` to `solver.step()`
- Pass `label` to `plot_results`
- Accept and reuse `osim_data` if provided; return it if computed

**Note:** The `f_velocity` field in demo output is a post-hoc diagnostic approximation using mean fiber length. The actual fV used by the GPU kernel is computed per-tet from `tet_fiber_length_prev`. These are independent.

- [ ] **Step 5: Update `if __name__` block for 3 experiments**

```python
if __name__ == "__main__":
    # Run 1: default params with fV
    osim = run_demo(label="default")

    # Run 2: low SNH stiffness (reuse OpenSim — same t_end and excitation)
    run_demo(label="low_snh", mu=500.0, lmbd=50_000.0, osim_data=osim)

    # Run 3: quasi-static (re-run OpenSim — different t_end and excitation_ramp)
    run_demo(label="quasistatic", t_end=2.0, excitation_ramp=1.0)
```

- [ ] **Step 6: Run the full demo**

Run: `uv run python -m vbd_muscle`
Expected: Produces 3 sets of output files in `output/`:
- `vbd_muscle_demo_default.png`, `vbd_muscle_demo_default_vbd.csv`
- `vbd_muscle_demo_low_snh.png`, `vbd_muscle_demo_low_snh_vbd.csv`
- `vbd_muscle_demo_quasistatic.png`, `vbd_muscle_demo_quasistatic_vbd.csv`
- Plus corresponding `_opensim.csv` files where OpenSim ran successfully.

- [ ] **Step 7: Run tests**

Run: `uv run python tests/test_phase1.py`
Expected: All PASS.

- [ ] **Step 8: Commit**

```bash
git add vbd_muscle/demo.py
git commit -m "Add fV to demo: labeled multi-run experiments with 50 iterations"
```

---

### Task 6: Verify and review output

- [ ] **Step 1: Inspect default run output**

Check `output/vbd_muscle_demo_default.png` — the VBD force curve should now show reduced active force during shortening (fV < 1) compared to the pre-fV baseline.

- [ ] **Step 2: Inspect low-SNH run**

Check `output/vbd_muscle_demo_low_snh.png` — with reduced elastic stiffness, VBD trajectory should be closer to OpenSim.

- [ ] **Step 3: Inspect quasi-static run**

Check `output/vbd_muscle_demo_quasistatic.png` — with slow activation, fV should stay near 1.0 throughout, and VBD/OpenSim should show better agreement.

- [ ] **Step 4: Final commit if any adjustments needed**
