"""VBD muscle demo: hanging muscle with gravity and activation.

Non-core utilities: fiber data extraction, plotting, and demo runner.
"""

import numpy as np
import os
import time

from .vbd_muscle import (
    _afl_np, _pfl_np,
    ModelBuilder, SolverVBD, build_mcs_coloring,
    activation_dynamics,
    force_velocity,
)


# ============================================================================
# Fiber data extraction
# ============================================================================

def compute_vbd_fiber_data(pos_np, tet_indices_np, tet_poses_np, fiber_dirs_np,
                           activation, dt=0.001, v_max=10.0, l_prev_mean=None):
    """Compute fiber stretch and normalized forces from current VBD state.

    Returns dict with mean/min/max normalized fiber length and mean normalized forces.
    """
    n_tets = len(tet_indices_np)
    stretches = np.empty(n_tets)
    f_active = np.empty(n_tets)
    f_passive = np.empty(n_tets)

    for e in range(n_tets):
        i, j, k, l = tet_indices_np[e]
        v0, v1, v2, v3 = pos_np[i], pos_np[j], pos_np[k], pos_np[l]
        Ds = np.column_stack([v1 - v0, v2 - v0, v3 - v0])
        F = Ds @ tet_poses_np[e]

        d0 = fiber_dirs_np[e]
        Fd0 = F @ d0
        l_tilde = max(np.linalg.norm(Fd0), 1e-8)

        stretches[e] = l_tilde
        f_active[e] = float(activation * _afl_np(l_tilde))
        f_passive[e] = float(_pfl_np(l_tilde))

    l_mean = float(stretches.mean())
    if l_prev_mean is not None and dt > 0:
        v_mean = (l_mean - l_prev_mean) / (dt * v_max)
        fv = float(force_velocity(np.clip(v_mean, -1.0, 1.0)))
    else:
        fv = 1.0  # isometric assumption for first sample

    return {
        'l_mean': l_mean,
        'l_min': float(stretches.min()),
        'l_max': float(stretches.max()),
        'f_active': float(f_active.mean()),
        'f_passive': float(f_passive.mean()),
        'f_total': float((f_active + f_passive).mean()),  # F-L only; fV reported separately
        'f_velocity': fv,
    }




# ============================================================================
# Demo
# ============================================================================

def run_demo(device="cuda:0", label="default", mu=5_000.0, lmbd=500_000.0,
             t_end=0.5, excitation_ramp=0.1, n_iterations=50):
    """Run VBD muscle simulation. Returns dict with VBD results and params."""
    import warp as wp

    # --- Parameters ---
    muscle_length = 0.30    # m
    muscle_radius = 0.01    # m
    ball_mass = 0.5         # kg
    sigma0 = 300_000.0      # Pa (peak isometric stress)
    k_damp = 0.01
    density = 1060.0        # kg/m^3
    dt = 0.001              # 1 ms
    n_steps = int(t_end / dt)

    # Excitation: ramp 0->1 over excitation_ramp seconds, then hold at 1.0
    excitation_func = (lambda t: 1.0) if excitation_ramp <= 0 else (lambda t: min(t / excitation_ramp, 1.0))

    # --- Check device ---
    try:
        wp.zeros(1, dtype=float, device=device)
    except Exception:
        device = "cpu"
        print("CUDA not available, falling back to CPU")

    # ==========================================================
    # VBD simulation
    # ==========================================================
    print("=" * 60)
    print(f"VBD Muscle Demo [{label}]")
    print("=" * 60)

    builder = ModelBuilder()
    top_ids, bottom_ids = builder.add_soft_cylinder(
        length=muscle_length, radius=muscle_radius,
        n_axial=6, n_radial=2, n_circ=8,
        mu=mu, lmbd=lmbd, k_damp=k_damp,
        sigma0=sigma0,
        density=density,
        fix_top=True,
        ball_mass=ball_mass,
    )

    model = builder.finalize(device=device)

    build_mcs_coloring(model, builder.tet_indices)

    solver = SolverVBD(model, iterations=n_iterations)
    state_in = model.state()
    state_out = model.state()

    # Cache tet data on CPU for fiber extraction
    tet_idx_np = np.array(builder.tet_indices, dtype=int)
    tet_poses_np = np.array(builder.tet_poses)
    fiber_dirs_np = np.array(builder.tet_fiber_dirs)

    print(f"Cylinder mesh: {model.particle_count} vertices, "
          f"{len(builder.tet_indices)} tets")
    print(f"Top vertices: {len(top_ids)}, Bottom vertices: {len(bottom_ids)}")
    print(f"Parameters: sigma0={sigma0}, mu={mu}, lmbd={lmbd}, "
          f"ball_mass={ball_mass}, dt={dt}")
    print(f"Running {n_steps} VBD steps...")

    vbd_times = []
    vbd_positions = []
    vbd_fiber_data = []
    activation = 0.0
    l_prev_mean = None

    t0 = time.time()
    for step in range(n_steps):
        t = step * dt
        exc = excitation_func(t)
        activation = float(activation_dynamics(exc, activation, dt))

        solver.step(state_in, state_out, dt, activation=activation, v_max=10.0)
        state_in, state_out = state_out, state_in

        # Record bottom vertex average Y and fiber data
        pos_np = state_in.particle_q.numpy()
        bottom_y = np.mean([pos_np[bid][1] for bid in bottom_ids])
        vbd_times.append(t + dt)
        vbd_positions.append(bottom_y)

        fd = compute_vbd_fiber_data(pos_np, tet_idx_np, tet_poses_np,
                                    fiber_dirs_np, activation,
                                    dt=dt, v_max=10.0, l_prev_mean=l_prev_mean)
        l_prev_mean = fd['l_mean']
        vbd_fiber_data.append(fd)

        if (step + 1) % 50 == 0:
            print(f"  Step {step+1:4d}/{n_steps}: t={t+dt:.4f}, "
                  f"a={activation:.4f}, bottom_y={bottom_y:.6f}, "
                  f"l~={vbd_fiber_data[-1]['l_mean']:.4f}")

    elapsed = time.time() - t0
    print(f"VBD simulation done in {elapsed:.2f}s")

    vbd_t = np.array(vbd_times)
    vbd_y = np.array(vbd_positions)

    print("\nVBD demo done.")
    return {
        'vbd_t': vbd_t,
        'vbd_y': vbd_y,
        'vbd_fiber_data': vbd_fiber_data,
        'muscle_length': muscle_length,
        'ball_mass': ball_mass,
        'sigma0': sigma0,
        'muscle_radius': muscle_radius,
        'excitation_func': excitation_func,
        't_end': t_end,
        'dt': dt,
    }


def run_opensim(result):
    """Run OpenSim comparison using params from a run_demo result."""
    try:
        print("Running OpenSim comparison...")
        from .osim_sliding_ball import osim_sliding_ball
        return osim_sliding_ball(
            result['muscle_length'], result['ball_mass'],
            result['sigma0'], result['muscle_radius'],
            result['excitation_func'], result['t_end'],
            dt=result['dt'])
    except Exception as e:
        print(f"OpenSim comparison failed: {e}")
        import traceback
        traceback.print_exc()
        return None


if __name__ == "__main__":
    # Run 1: default params with fV
    r1 = run_demo(label="default")
    osim = run_opensim(r1)

    from scripts.plot_sliding_ball import  plot_sliding_ball
    plot_sliding_ball(r1['vbd_t'], r1['vbd_y'], r1['vbd_fiber_data'], osim, label="default")

    # Run 2: low SNH stiffness (reuse OpenSim -- same t_end and excitation)
    r2 = run_demo(label="low_snh", mu=500.0, lmbd=50_000.0)
    plot_sliding_ball(r2['vbd_t'], r2['vbd_y'], r2['vbd_fiber_data'], osim, label="low_snh")

    # Run 3: quasi-static (re-run OpenSim -- different t_end and excitation_ramp)
    r3 = run_demo(label="quasistatic", t_end=2.0, excitation_ramp=1.0)
    osim3 = run_opensim(r3)
    plot_sliding_ball(r3['vbd_t'], r3['vbd_y'], r3['vbd_fiber_data'], osim3, label="quasistatic")
