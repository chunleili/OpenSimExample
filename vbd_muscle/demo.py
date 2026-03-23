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
)


# ============================================================================
# Fiber data extraction
# ============================================================================

def activation_dynamics_step(excitation, activation, dt, tau_a=0.015, tau_d=0.060):
    """One implicit Euler step of DGF activation dynamics."""
    tau = tau_a + (tau_d - tau_a) * 0.5 * (1.0 - np.tanh(10.0 * (excitation - activation)))
    a_new = (activation + dt * excitation / tau) / (1.0 + dt / tau)
    return float(np.clip(a_new, 0.0, 1.0))


def compute_vbd_fiber_data(pos_np, tet_indices_np, tet_poses_np, fiber_dirs_np, activation):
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

    return {
        'l_mean': float(stretches.mean()),
        'l_min': float(stretches.min()),
        'l_max': float(stretches.max()),
        'f_active': float(f_active.mean()),
        'f_passive': float(f_passive.mean()),
        'f_total': float((f_active + f_passive).mean()),
    }


# ============================================================================
# Plotting
# ============================================================================

def plot_results(vbd_t, vbd_y, vbd_fiber, osim_data=None):
    """Create 2x2 comparison figure: trajectory, fiber length, F-L curve, force.

    Args:
        vbd_t: VBD time array.
        vbd_y: VBD ball Y position array.
        vbd_fiber: list of dicts from compute_vbd_fiber_data per step.
        osim_data: dict from build_and_run_opensim, or None.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    has_osim = osim_data is not None and len(osim_data.get('times', [])) > 0

    # Extract VBD fiber arrays
    vbd_l_mean = np.array([d['l_mean'] for d in vbd_fiber])
    vbd_f_active = np.array([d['f_active'] for d in vbd_fiber])
    vbd_f_passive = np.array([d['f_passive'] for d in vbd_fiber])
    vbd_f_total = np.array([d['f_total'] for d in vbd_fiber])

    # --- (0,0) Ball Y position vs time ---
    ax = axes[0, 0]
    ax.plot(vbd_t, vbd_y, "b-", linewidth=1.5, label="VBD")
    if has_osim:
        ax.plot(osim_data['times'], osim_data['positions'], "r--", linewidth=1.5, label="OpenSim")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Ball Y position (m)")
    ax.set_title("Ball Trajectory")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # --- (0,1) Normalized fiber length vs time ---
    ax = axes[0, 1]
    ax.plot(vbd_t, vbd_l_mean, "b-", linewidth=1.5, label="VBD (mean)")
    if has_osim:
        ax.plot(osim_data['times'], osim_data['norm_fiber_lengths'], "r--",
                linewidth=1.5, label="OpenSim")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Normalized fiber length")
    ax.set_title("Fiber Length Over Time")
    ax.axhline(y=1.0, color='gray', linestyle=':', alpha=0.5, label="Optimal ($\\tilde{l}$=1)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # --- (1,0) F-L curve with operating points ---
    ax = axes[1, 0]
    l_norm = np.linspace(0.2, 1.8, 200)
    fa = _afl_np(l_norm)
    fp = _pfl_np(l_norm)
    ftotal = fa + fp  # total at a=1

    ax.plot(l_norm, fa, "b-", linewidth=1.0, alpha=0.4, label="Active $f_L$")
    ax.plot(l_norm, fp, "g-", linewidth=1.0, alpha=0.4, label="Passive $f_{PE}$")
    ax.plot(l_norm, ftotal, "k--", linewidth=1.0, alpha=0.4, label="Total (a=1)")

    # VBD operating trajectory
    ax.scatter(vbd_l_mean, vbd_f_total, c=vbd_t, cmap='Blues', s=3, zorder=5, label="VBD trajectory")
    if has_osim:
        fmax = osim_data.get('max_iso_force', 1.0)
        osim_nfl = osim_data['norm_fiber_lengths']
        osim_norm_force = osim_data['forces'] / fmax
        ax.scatter(osim_nfl, osim_norm_force, c=osim_data['times'],
                   cmap='Reds', s=3, zorder=5, label="OpenSim trajectory")

    ax.set_xlabel("Normalized fiber length ($\\tilde{l}$)")
    ax.set_ylabel("Normalized force")
    ax.set_title("Force-Length Operating Points")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0.2, 1.8)
    ax.set_ylim(-0.05, 2.0)

    # --- (1,1) Force vs time ---
    ax = axes[1, 1]
    ax.plot(vbd_t, vbd_f_active, "b-", linewidth=1.0, label="VBD active")
    ax.plot(vbd_t, vbd_f_passive, "b--", linewidth=1.0, alpha=0.6, label="VBD passive")
    ax.plot(vbd_t, vbd_f_total, "b-", linewidth=1.5, alpha=0.8, label="VBD total")
    if has_osim:
        fmax = osim_data.get('max_iso_force', 1.0)
        ax.plot(osim_data['times'], osim_data['active_forces'] / fmax, "r-",
                linewidth=1.0, label="OpenSim active")
        ax.plot(osim_data['times'], osim_data['passive_forces'] / fmax, "r--",
                linewidth=1.0, alpha=0.6, label="OpenSim passive")
        ax.plot(osim_data['times'], osim_data['forces'] / fmax, "r-",
                linewidth=1.5, alpha=0.8, label="OpenSim total")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Normalized force")
    ax.set_title("Fiber Force Over Time")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    os.makedirs("output", exist_ok=True)
    fig.savefig("output/vbd_muscle_demo.png", dpi=150)
    print("Plot saved to output/vbd_muscle_demo.png")
    plt.close(fig)

    # --- Save CSV data ---
    import csv

    # VBD data
    vbd_csv = "output/vbd_muscle_demo_vbd.csv"
    with open(vbd_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time", "ball_y", "norm_fiber_length", "f_active", "f_passive", "f_total"])
        for i in range(len(vbd_t)):
            w.writerow([vbd_t[i], vbd_y[i], vbd_l_mean[i],
                        vbd_f_active[i], vbd_f_passive[i], vbd_f_total[i]])
    print(f"VBD CSV saved to {vbd_csv}")

    # OpenSim data
    if has_osim:
        fmax = osim_data.get('max_iso_force', 1.0)
        osim_csv = "output/vbd_muscle_demo_opensim.csv"
        with open(osim_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["time", "ball_y", "norm_fiber_length",
                         "f_active_norm", "f_passive_norm", "f_total_norm",
                         "f_active_raw", "f_passive_raw", "f_total_raw", "max_iso_force"])
            for i in range(len(osim_data['times'])):
                w.writerow([
                    osim_data['times'][i], osim_data['positions'][i],
                    osim_data['norm_fiber_lengths'][i],
                    osim_data['active_forces'][i] / fmax,
                    osim_data['passive_forces'][i] / fmax,
                    osim_data['forces'][i] / fmax,
                    osim_data['active_forces'][i],
                    osim_data['passive_forces'][i],
                    osim_data['forces'][i],
                    fmax,
                ])
        print(f"OpenSim CSV saved to {osim_csv}")


# ============================================================================
# Demo
# ============================================================================

def run_demo(device="cuda:0"):
    """Run VBD muscle demo with OpenSim comparison."""
    import warp as wp

    # --- Parameters ---
    muscle_length = 0.30    # m
    muscle_radius = 0.01    # m
    ball_mass = 0.5         # kg
    sigma0 = 300_000.0      # Pa (peak isometric stress)
    mu = 5_000.0            # Pa (shear modulus)
    lmbd = 500_000.0        # Pa (bulk modulus)
    k_damp = 0.01
    density = 1060.0        # kg/m^3
    dt = 0.001              # 1 ms
    n_iterations = 20
    t_end = 0.5             # s
    n_steps = int(t_end / dt)

    # Excitation: ramp 0->1 over 0.1s, then hold at 1.0
    def excitation_func(t):
        return min(t / 0.1, 1.0)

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
    print("VBD Muscle Demo")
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

    t0 = time.time()
    for step in range(n_steps):
        t = step * dt
        exc = excitation_func(t)
        activation = activation_dynamics_step(exc, activation, dt)

        solver.step(state_in, state_out, dt, activation=activation)
        state_in, state_out = state_out, state_in

        # Record bottom vertex average Y and fiber data
        pos_np = state_in.particle_q.numpy()
        bottom_y = np.mean([pos_np[bid][1] for bid in bottom_ids])
        vbd_times.append(t + dt)
        vbd_positions.append(bottom_y)

        # Sample fiber data every 5 steps (avoid overhead)
        if (step + 1) % 5 == 0 or step == 0:
            fd = compute_vbd_fiber_data(pos_np, tet_idx_np, tet_poses_np,
                                        fiber_dirs_np, activation)
            vbd_fiber_data.append(fd)
        else:
            vbd_fiber_data.append(vbd_fiber_data[-1] if vbd_fiber_data else
                                  {'l_mean': 1.0, 'l_min': 1.0, 'l_max': 1.0,
                                   'f_active': 0.0, 'f_passive': 0.0, 'f_total': 0.0})

        if (step + 1) % 50 == 0:
            print(f"  Step {step+1:4d}/{n_steps}: t={t+dt:.4f}, "
                  f"a={activation:.4f}, bottom_y={bottom_y:.6f}, "
                  f"l~={vbd_fiber_data[-1]['l_mean']:.4f}")

    elapsed = time.time() - t0
    print(f"VBD simulation done in {elapsed:.2f}s")

    vbd_t = np.array(vbd_times)
    vbd_y = np.array(vbd_positions)

    # ==========================================================
    # OpenSim comparison
    # ==========================================================
    osim_data = None
    try:
        print("Running OpenSim comparison...")
        from .example_opensim import osim_sliding_ball
        osim_data = osim_sliding_ball(
            muscle_length, ball_mass, sigma0, muscle_radius,
            excitation_func, t_end, dt=dt)
    except Exception as e:
        print(f"OpenSim comparison failed: {e}")
        import traceback
        traceback.print_exc()

    # ==========================================================
    # Plot results
    # ==========================================================
    plot_results(vbd_t, vbd_y, vbd_fiber_data, osim_data)

    print("\nDone.")


if __name__ == "__main__":
    run_demo()
