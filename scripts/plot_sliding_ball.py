"""Plot VBD vs OpenSim sliding-ball comparison from saved data files.

Usage:
    python scripts/plot_sliding_ball.py [--vbd VBD.npz] [--sto OPENSIM.sto]
"""
import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# ============================================================================
# DGF force-length curves (inline, no warp dependency)
# ============================================================================
b11, b21, b31, b41 = 0.814483478343008, 1.05503342897057, 0.162384573599574, 0.0633034484654646
b12, b22, b32, b42 = 0.433004984392647, 0.716775413397760, -0.029947116970696, 0.200356847296188
b13, b23, b33, b43 = 0.100, 1.0, 0.354560257692329, 0.0
KPE = 4.0

def _gaussian(x, b1, b2, b3, b4):
    s = b3 + b4 * x
    return b1 * np.exp(-0.5 * (x - b2) ** 2 / s ** 2)

def _afl_np(l_norm):
    x = np.asarray(l_norm, dtype=float)
    return _gaussian(x, b11, b21, b31, b41) + _gaussian(x, b12, b22, b32, b42) + _gaussian(x, b13, b23, b33, b43)

def _pfl_np(l_norm):
    x = np.asarray(l_norm, dtype=float)
    offset = np.exp(KPE * (0.2 - 1.0) / 0.6)
    denom = np.exp(KPE) - offset
    exponent = np.clip(KPE * (x - 1.0) / 0.6, -50.0, 50.0)
    return (np.exp(exponent) - offset) / denom


# ============================================================================
# Data loading
# ============================================================================
def load_vbd_npz(path):
    """Load VBD results from .npz file."""
    d = np.load(path)
    return {
        'times': d['times'],
        'positions': d['positions'],
        'velocities': d['velocities'] if 'velocities' in d else None,
        'norm_fiber_lengths': d['norm_fiber_lengths'],
        'f_active': d['f_active'],
        'f_passive': d['f_passive'],
        'f_total': d['f_total'],
        'f_velocity': d['f_velocity'],
        'sigma0': float(d['sigma0']),
        'radius': float(d['radius']),
        'ball_mass': float(d['ball_mass']),
    }


def load_osim_sto(path):
    """Load OpenSim results from .sto file."""
    with open(path) as f:
        # Skip header lines until 'endheader'
        for line in f:
            if line.strip() == "endheader":
                break
        col_names = f.readline().strip().split('\t')
        rows = []
        for line in f:
            rows.append([float(v) for v in line.strip().split('\t')])
    data = np.array(rows)
    result = {}
    for i, name in enumerate(col_names):
        result[name] = data[:, i]
    return result


# ============================================================================
# Plotting
# ============================================================================
def plot_sliding_ball(vbd, osim_data=None, label="default"):
    """Create 2x2 comparison figure from loaded data dicts."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    vbd_t = vbd['times']
    vbd_y = vbd['positions']
    vbd_l_mean = vbd['norm_fiber_lengths']
    vbd_f_active = vbd['f_active']
    vbd_f_passive = vbd['f_passive']
    vbd_f_total = vbd['f_total']
    vbd_fv = vbd['f_velocity']

    has_osim = osim_data is not None and 'time' in osim_data

    # --- (0,0) Ball position vs time ---
    ax = axes[0, 0]
    ax.plot(vbd_t, vbd_y, "b-", linewidth=1.5, label="VBD")
    if has_osim:
        ax.plot(osim_data['time'], osim_data['position'], "r--", linewidth=1.5, label="OpenSim")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Ball position (m)")
    ax.set_title("Ball Trajectory")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # --- (0,1) Normalized fiber length vs time ---
    ax = axes[0, 1]
    ax.plot(vbd_t, vbd_l_mean, "b-", linewidth=1.5, label="VBD (mean)")
    if has_osim:
        ax.plot(osim_data['time'], osim_data['norm_fiber_length'], "r--",
                linewidth=1.5, label="OpenSim")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Normalized fiber length")
    ax.set_title("Fiber Length Over Time")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # --- (1,0) DGF Force-Length Curves ---
    ax = axes[1, 0]
    l_norm = np.linspace(0.2, 1.8, 200)
    fa = _afl_np(l_norm)
    fp = _pfl_np(l_norm)
    ax.plot(l_norm, fa, "b-", linewidth=1.5, label="Active $f_L$")
    ax.plot(l_norm, fp, "g-", linewidth=1.5, label="Passive $f_{PE}$")
    ax.plot(l_norm, fa + fp, "k--", linewidth=1.2, alpha=0.6, label="Total (a=1)")

    # Equilibrium: F/F_max = Weight/F_max → find l~ on F-L curve
    fmax = vbd['sigma0'] * np.pi * vbd['radius'] ** 2
    ball_mass = float(vbd['ball_mass']) if 'ball_mass' in vbd else 10.0
    eq_force = ball_mass * 9.81 / fmax
    # Mark actual simulation equilibrium points
    ax.axhline(y=eq_force, color='gray', linestyle=':', alpha=0.4,
               label=f"Weight/F$_{{max}}$={eq_force:.2f}")
    vbd_l_eq = float(vbd_l_mean[-1])
    ax.axvline(x=vbd_l_eq, color='b', linestyle=':', alpha=0.4)
    ax.plot(vbd_l_eq, eq_force, 'bo', ms=8, zorder=6,
            label=f"VBD eq. $\\tilde{{l}}$={vbd_l_eq:.2f}")
    if has_osim:
        osim_l_eq = float(osim_data['norm_fiber_length'][-1])
        ax.axvline(x=osim_l_eq, color='r', linestyle=':', alpha=0.4)
        ax.plot(osim_l_eq, eq_force, 'rs', ms=8, zorder=6,
                label=f"OpenSim eq. $\\tilde{{l}}$={osim_l_eq:.2f}")

    ax.set_xlabel("Normalized fiber length ($\\tilde{l}$)")
    ax.set_ylabel("Normalized force")
    ax.set_title("DGF Force-Length Curves")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0.2, 1.8)
    ax.set_ylim(-0.05, 1.2)

    # --- (1,1) Force on ball vs time ---
    # Use velocity (from solver) with first-order differentiation: F = m*(g + dv/dt)
    ax = axes[1, 1]
    fmax = vbd['sigma0'] * np.pi * vbd['radius'] ** 2
    ball_mass = float(vbd['ball_mass']) if 'ball_mass' in vbd else 10.0

    if vbd['velocities'] is not None:
        # First-order diff of velocity (less noisy than second-order of position)
        vbd_vz = vbd['velocities']
        dt_vbd = np.diff(vbd_t)
        acc = np.diff(vbd_vz) / dt_vbd
        vbd_force = ball_mass * (9.81 + acc)
        vbd_force_t = vbd_t[:-1]
    else:
        # Fallback: second-order diff of position
        dt_vbd = np.diff(vbd_t)
        vel = np.diff(vbd_y) / dt_vbd
        acc = np.diff(vel) / dt_vbd[:-1]
        vbd_force = ball_mass * (9.81 + acc)
        vbd_force_t = vbd_t[1:-1]

    ax.plot(vbd_force_t, vbd_force / fmax, "b-", linewidth=1.5, label="VBD")
    ax.axhline(y=ball_mass * 9.81 / fmax, color='gray', linestyle=':', alpha=0.5,
               label=f"Weight/F_max={ball_mass*9.81/fmax:.3f}")
    if has_osim:
        ax.plot(osim_data['time'], osim_data['force'] / fmax, "r--",
                linewidth=1.5, label="OpenSim")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Force / F_max")
    ax.set_title("Effective Force on Ball")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    os.makedirs("output", exist_ok=True)
    out_path = f"output/vbd_muscle_demo_{label}.png"
    fig.savefig(out_path, dpi=150)
    print(f"Plot saved to {out_path}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Plot VBD vs OpenSim sliding-ball comparison")
    parser.add_argument("--vbd", default="output/vbd_muscle_sliding_ball.npz",
                        help="Path to VBD .npz file")
    parser.add_argument("--sto", default="output/opensim_sliding_ball.sto",
                        help="Path to OpenSim .sto file")
    parser.add_argument("--label", default="default")
    args = parser.parse_args()

    # Try both local and RLMuscle-dev paths for VBD data
    vbd_path = args.vbd
    if not os.path.exists(vbd_path):
        alt = os.path.join("D:/dev/RLMuscle-dev", args.vbd)
        if os.path.exists(alt):
            vbd_path = alt

    print(f"Loading VBD data from {vbd_path}")
    vbd = load_vbd_npz(vbd_path)
    print(f"  {len(vbd['times'])} time points")

    osim = None
    if os.path.exists(args.sto):
        print(f"Loading OpenSim data from {args.sto}")
        osim = load_osim_sto(args.sto)
        print(f"  {len(osim['time'])} time points")
    else:
        print(f"No OpenSim .sto found at {args.sto}, plotting VBD only")

    plot_sliding_ball(vbd, osim, label=args.label)


if __name__ == "__main__":
    main()
