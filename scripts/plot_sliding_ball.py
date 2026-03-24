# ============================================================================
# Plotting
# ============================================================================

def plot_sliding_ball(vbd_t, vbd_y, vbd_fiber, osim_data=None, label="default"):
    """Create 2x2 comparison figure: trajectory, fiber length, F-L curve, force.

    Args:
        vbd_t: VBD time array.
        vbd_y: VBD ball Y position array.
        vbd_fiber: list of dicts from compute_vbd_fiber_data per step.
        osim_data: dict from build_and_run_opensim, or None.
        label: experiment label for output filenames.
    """
    import numpy as np
    import os
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from vbd_muscle.osim_sliding_ball import _afl_np, _pfl_np

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    has_osim = osim_data is not None and len(osim_data.get('times', [])) > 0

    # Extract VBD fiber arrays
    vbd_l_mean = np.array([d['l_mean'] for d in vbd_fiber])
    vbd_f_active = np.array([d['f_active'] for d in vbd_fiber])
    vbd_f_passive = np.array([d['f_passive'] for d in vbd_fiber])
    vbd_f_total = np.array([d['f_total'] for d in vbd_fiber])
    vbd_fv = np.array([d['f_velocity'] for d in vbd_fiber])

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
    ax.plot(vbd_t, vbd_fv, "b:", linewidth=1.0, alpha=0.8, label="VBD f_V")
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
    fig.savefig(f"output/vbd_muscle_demo_{label}.png", dpi=150)
    print(f"Plot saved to output/vbd_muscle_demo_{label}.png")
    plt.close(fig)

    # --- Save CSV data ---
    import csv

    # VBD data
    vbd_csv = f"output/vbd_muscle_demo_{label}_vbd.csv"
    with open(vbd_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time", "ball_y", "norm_fiber_length", "f_active", "f_passive", "f_total", "f_velocity"])
        for i in range(len(vbd_t)):
            w.writerow([vbd_t[i], vbd_y[i], vbd_l_mean[i],
                        vbd_f_active[i], vbd_f_passive[i], vbd_f_total[i], vbd_fv[i]])
    print(f"VBD CSV saved to {vbd_csv}")

    # OpenSim data
    if has_osim:
        fmax = osim_data.get('max_iso_force', 1.0)
        osim_csv = f"output/vbd_muscle_demo_{label}_opensim.csv"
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