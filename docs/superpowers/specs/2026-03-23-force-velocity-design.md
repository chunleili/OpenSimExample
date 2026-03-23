# Add Force-Velocity to VBD Muscle Kernel

## Goal

Add the DeGroote-Fregly 2016 force-velocity (fV) relationship to the VBD muscle solver, using finite-difference fiber velocity from the previous time step. Increase solver iterations. Run comparison experiments against OpenSim.

## Changes

### vbd_muscle.py

**New Warp function `force_velocity_wp(v_norm: float) -> float`:**
- Identity: `arcsinh(x) = log(x + sqrt(x^2 + 1))`
- `fV(v) = d1 * arcsinh(d2*v + d3) + d4` — identical to the NumPy `force_velocity()` at line 83
- Uses existing constants `d1_fv..d4_fv`
- Clamp `v_norm` to `[-1.0, 1.0]` before evaluation (shortening capped at v_max, lengthening capped symmetrically)

**New storage — `tet_fiber_length_prev`:**
- `wp.array(dtype=float)` on model, length = number of tets
- Initialized by computing actual rest-state `l_tilde = |F * d0|` from initial positions in `ModelBuilder.finalize()` (not a scalar 1.0, to avoid first-step velocity spike)

**New kernel `snapshot_fiber_lengths`:**
- Per-tet kernel, inputs: `pos: wp.array(dtype=wp.vec3)`, `tet_indices: wp.array(dtype=wp.int32, ndim=2)`, `tet_poses: wp.array(dtype=wp.mat33)`, `tet_fiber_dirs: wp.array(dtype=wp.vec3)`, output: `fiber_length_out: wp.array(dtype=float)`
- Computes `F = Ds * Dm_inv`, then `l_tilde = |F * d0|`, writes to output
- Called once at start of `SolverVBD.step()`, reads from `state_in.particle_q` (start-of-step positions, before inertia prediction)

**Modified `evaluate_snh_fiber_force_and_hessian`:**
- New parameters: `fiber_length_prev: wp.array(dtype=float)`, `v_max: float`
- Read `l_prev = fiber_length_prev[tet_id]`
- Compute `v_norm = clamp((l_tilde - l_prev) / (dt * v_max), -1.0, 1.0)`
- Compute `fV = force_velocity_wp(v_norm)`
- Force becomes: `f_total = sigma0 * (activation * fL * fV + fPE)`
- Hessian: treat fV as constant (quasi-Newton)

**Modified `solve_elasticity` kernel:**
- New parameters after `activation`: `fiber_length_prev: wp.array(dtype=float)`, `v_max: float`
- Pass through to `evaluate_snh_fiber_force_and_hessian`

**Modified `SolverVBD.step()`:**
- Accept `v_max` parameter (default 10.0)
- Launch `snapshot_fiber_lengths` on `state_in.particle_q` at step start, before `forward_step`
- Pass `model.tet_fiber_length_prev` and `v_max` through to `solve_elasticity`

### demo.py

**Solver changes:**
- `n_iterations`: 20 → 50
- `v_max = 10.0` passed to solver

**Fiber data extraction (`compute_vbd_fiber_data`):**
- New parameter: `l_prev_mean: float` (previous step's mean fiber length, tracked in the demo loop)
- Compute `v_mean = (l_mean - l_prev_mean) / (dt * v_max)` and `fV = force_velocity(v_mean)`
- Return `f_velocity` in output dict
- Caller tracks `l_prev_mean` across steps (initialized from first-step's l_mean)

**Plotting and CSV:**
- Add fV to force-vs-time subplot
- Add fV column to CSV output

**Comparison experiments — `run_demo` accepts a `label` parameter:**
- `plot_results` and CSV writers take a `label` string, output to `output/vbd_muscle_demo_{label}.png` and `output/vbd_muscle_demo_{label}_vbd.csv` etc.
- Three calls from a new `main()` or `if __name__` block:
  1. `label="default"` — current parameters with fV
  2. `label="low_snh"` — `mu=500, lmbd=50000` (1/10 of default)
  3. `label="quasistatic"` — `t_end=2.0`, excitation ramp over 1s
- OpenSim runs once for default params; the low_snh and quasistatic runs reuse or re-run OpenSim as appropriate

## Constants

- `v_max = 10.0` optimal fiber lengths/second (matches OpenSim `max_contraction_velocity`)
- DGF fV constants already in code: `d1_fv=-0.3211, d2_fv=-8.149, d3_fv=-0.374, d4_fv=0.8825`
- `arcsinh(x) = log(x + sqrt(x^2 + 1))` — the Warp implementation must use this identity since Warp has no `arcsinh` builtin

## Hessian Treatment

fV is treated as a constant in the Hessian (quasi-Newton). Full second-order derivative of fV w.r.t. position would require chain rule through `v_norm → l_tilde → F → pos` and couple to the time-stepping scheme. The quasi-Newton approach is standard for this type of rate-dependent constitutive model in VBD.

## Risk

- fV depends on `l_prev` from the previous step, introducing a one-step lag. At `dt=0.001` and `v_max=10`, this is acceptable.
- Increased iterations (50) will ~2.5x the simulation time. Acceptable for validation.
- First-step initialization uses actual rest-state fiber lengths to avoid spurious velocity.
