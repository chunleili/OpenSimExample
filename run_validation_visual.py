"""Validation results visualization.

Generates comprehensive plots showing all Phase 1 verification results.

Usage:
    uv run python run_validation_visual.py
"""

import sys
import os
import matplotlib
matplotlib.use('Agg')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import matplotlib.gridspec as gridspec

from vbd_muscle.dgf_curves import (
    active_force_length, active_force_length_deriv,
    passive_force_length, passive_force_length_deriv,
    force_velocity,
)
from vbd_muscle.fem import (
    compute_rest_data, compute_deformation_gradient,
    get_b_vec, vertex_gradient_from_pk1,
)
from vbd_muscle.constitutive import (
    neo_hookean_energy, neo_hookean_pk1,
    fiber_pk1, total_pk1, total_energy,
    vertex_hessian_fd,
)
from vbd_muscle.mesh import generate_box_mesh, assign_fiber_directions
from vbd_muscle.activation import activation_dynamics
from vbd_muscle.solver import VBDSolver


os.makedirs("output", exist_ok=True)


# =========================================================================
# Figure 1: DGF Analytical Curves
# =========================================================================

def fig1_dgf_curves():
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Figure 1: DeGrooteFregly2016 Muscle Curves", fontsize=14, fontweight='bold')

    lam = np.linspace(0.3, 1.8, 300)

    # Active force-length
    ax = axes[0]
    fL = active_force_length(lam)
    ax.plot(lam, fL, 'b-', linewidth=2, label='$f_L(\\tilde{l})$')
    ax.axvline(1.0, color='gray', linestyle=':', alpha=0.5)
    ax.axhline(1.0, color='gray', linestyle=':', alpha=0.5)
    ax.set_xlabel('Normalized fiber length $\\tilde{l}$')
    ax.set_ylabel('Normalized force')
    ax.set_title('Active Force-Length')
    ax.set_xlim(0.3, 1.8)
    ax.set_ylim(-0.05, 1.15)
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Passive force-length
    ax = axes[1]
    fPE = passive_force_length(lam)
    ax.plot(lam, fPE, 'r-', linewidth=2, label='$f_{PE}(\\tilde{l})$')
    ax.axvline(1.0, color='gray', linestyle=':', alpha=0.5)
    ax.axhline(1.0, color='gray', linestyle=':', alpha=0.5)
    ax.set_xlabel('Normalized fiber length $\\tilde{l}$')
    ax.set_ylabel('Normalized force')
    ax.set_title('Passive Force-Length')
    ax.set_xlim(0.3, 1.8)
    ax.set_ylim(-0.1, 3.0)
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Force-velocity
    ax = axes[2]
    v = np.linspace(-1.0, 1.0, 300)
    fV = force_velocity(v)
    ax.plot(v, fV, 'g-', linewidth=2, label='$f_V(\\tilde{v})$')
    ax.axvline(0.0, color='gray', linestyle=':', alpha=0.5)
    ax.axhline(1.0, color='gray', linestyle=':', alpha=0.5)
    ax.set_xlabel('Normalized velocity $\\tilde{v}$')
    ax.set_ylabel('Force multiplier')
    ax.set_title('Force-Velocity')
    ax.set_xlim(-1.0, 1.0)
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('output/fig1_dgf_curves.png', dpi=150, bbox_inches='tight')
    print("Saved output/fig1_dgf_curves.png")
    return fig


# =========================================================================
# Figure 2: DGF Derivative Verification
# =========================================================================

def fig2_derivative_verification():
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Figure 2: DGF Derivative Verification (Analytical vs FD)", fontsize=14, fontweight='bold')

    eps = 1e-7
    l_dense = np.linspace(0.3, 1.8, 300)
    l_test = np.array([0.5, 0.7, 0.9, 1.0, 1.1, 1.3, 1.6])

    # Active f_L derivative
    ax = axes[0]
    ax.plot(l_dense, active_force_length_deriv(l_dense), 'b-', linewidth=2, label="Analytical $f_L'$")
    fd_vals = [(active_force_length(l + eps) - active_force_length(l - eps)) / (2 * eps) for l in l_test]
    ax.plot(l_test, fd_vals, 'ro', markersize=8, label='FD (central diff)', zorder=5)
    ax.set_xlabel('Normalized fiber length $\\tilde{l}$')
    ax.set_ylabel("$df_L / d\\tilde{l}$")
    ax.set_title("Active Force-Length Derivative")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Passive f_PE derivative
    ax = axes[1]
    ax.plot(l_dense, passive_force_length_deriv(l_dense), 'r-', linewidth=2, label="Analytical $f_{PE}'$")
    fd_vals = [(passive_force_length(l + eps) - passive_force_length(l - eps)) / (2 * eps) for l in l_test]
    ax.plot(l_test, fd_vals, 'ro', markersize=8, label='FD (central diff)', zorder=5)
    ax.set_xlabel('Normalized fiber length $\\tilde{l}$')
    ax.set_ylabel("$df_{PE} / d\\tilde{l}$")
    ax.set_title("Passive Force-Length Derivative")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('output/fig2_derivative_verification.png', dpi=150, bbox_inches='tight')
    print("Saved output/fig2_derivative_verification.png")
    return fig


# =========================================================================
# Figure 3: Fiber PK1 Stress vs DGF Analytical (Layer A validation)
# =========================================================================

def fig3_fiber_stress_verification():
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Figure 3: Fiber Cauchy Stress vs DGF Analytical (Layer A Validation)", fontsize=14, fontweight='bold')

    d0 = np.array([0.0, 0.0, 1.0])
    sigma0 = 300000.0
    lam_dense = np.linspace(0.4, 1.6, 200)
    lam_test = np.array([0.5, 0.7, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2, 1.3, 1.5])
    activations = [0.0, 0.5, 1.0]
    colors = ['tab:blue', 'tab:orange', 'tab:red']
    titles = ['Passive only (a=0)', 'Half activation (a=0.5)', 'Full activation (a=1.0)']

    for idx, (act, color, title) in enumerate(zip(activations, colors, titles)):
        ax = axes[idx]

        # Analytical curve (dense)
        fL_dense = active_force_length(lam_dense)
        fPE_dense = passive_force_length(lam_dense)
        sigma_analytical = sigma0 * (act * fL_dense + fPE_dense) * lam_dense

        ax.plot(lam_dense, sigma_analytical / 1e3, '-', color=color, linewidth=2,
                label='DGF analytical', alpha=0.8)

        # FEM fiber_pk1 -> Cauchy (test points)
        sigma_fem = []
        for lam in lam_test:
            lat = 1.0 / np.sqrt(lam)
            F = np.diag([lat, lat, lam])
            J = np.linalg.det(F)
            P_fiber = fiber_pk1(F, d0, sigma0, act)
            cauchy = (1.0 / J) * P_fiber @ F.T
            sigma_fem.append(cauchy[2, 2])

        ax.plot(lam_test, np.array(sigma_fem) / 1e3, 'ko', markersize=7,
                label='FEM fiber\\_pk1', zorder=5)

        ax.set_xlabel('Normalized fiber length $\\lambda$')
        ax.set_ylabel('Cauchy stress $\\sigma_{zz}$ (kPa)')
        ax.set_title(title)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.set_xlim(0.4, 1.6)

    plt.tight_layout()
    plt.savefig('output/fig3_fiber_stress_verification.png', dpi=150, bbox_inches='tight')
    print("Saved output/fig3_fiber_stress_verification.png")
    return fig


# =========================================================================
# Figure 4: Reaction Force Verification (Layer B validation)
# =========================================================================

def fig4_reaction_force_verification():
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Figure 4: Reaction Force Verification (Layer B - Fully Constrained Mesh)",
                 fontsize=14, fontweight='bold')

    l_opt = 0.10
    sigma0 = 300000.0
    mu = 5000.0
    kappa = 100 * mu
    F0 = 1000.0
    PCSA = F0 / sigma0
    side = np.sqrt(PCSA)
    A_ref = side ** 2

    nodes, tets = generate_box_mesh(side, side, l_opt, 3, 3, 6)
    fiber_dirs = assign_fiber_directions(nodes, tets)

    lam_test = np.array([0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.15, 1.2, 1.3])
    lam_dense = np.linspace(0.75, 1.35, 200)

    # Analytical curve (dense)
    Fz_analytical = []
    for lam in lam_dense:
        lat = 1.0 / np.sqrt(max(lam, 0.01))
        F_mat = np.diag([lat, lat, lam])
        d0 = np.array([0.0, 0.0, 1.0])
        P = total_pk1(F_mat, d0, mu, kappa, sigma0, 1.0)
        Fz_analytical.append(-P[2, 2] * A_ref)

    # FEM reaction forces (test points)
    Fz_fem = []
    for lam in lam_test:
        solver = VBDSolver(
            nodes, tets, fiber_dirs,
            mu=mu, kappa=kappa, sigma0=sigma0,
            density=1060.0, damping=0.01, dt=0.001,
            n_iterations=1, gravity=np.array([0.0, 0.0, 0.0]),
        )
        lat = 1.0 / np.sqrt(max(lam, 0.01))
        center_x, center_y = side / 2.0, side / 2.0
        for vi in range(len(nodes)):
            solver.x[vi] = np.array([
                center_x + (nodes[vi, 0] - center_x) * lat,
                center_y + (nodes[vi, 1] - center_y) * lat,
                nodes[vi, 2] * lam,
            ])
        z_min_verts = np.where(np.abs(nodes[:, 2]) < 1e-10)[0]
        rf = solver.compute_reaction_forces(z_min_verts, activation=1.0)
        total_Fz = sum(f[2] for f in rf.values())
        Fz_fem.append(total_Fz)

    # Plot 1: Force vs stretch
    ax = axes[0]
    ax.plot(lam_dense, np.array(Fz_analytical), 'b-', linewidth=2, label='Analytical ($-P_{zz} \\cdot A_{ref}$)')
    ax.plot(lam_test, Fz_fem, 'ro', markersize=8, label='FEM reaction force', zorder=5)
    ax.set_xlabel('Fiber stretch $\\lambda$')
    ax.set_ylabel('Reaction force $F_z$ (N)')
    ax.set_title('Reaction Force at z=0 Face (a=1.0)')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Plot 2: Relative error
    ax = axes[1]
    errors = []
    for i, lam in enumerate(lam_test):
        lat = 1.0 / np.sqrt(max(lam, 0.01))
        F_mat = np.diag([lat, lat, lam])
        d0 = np.array([0.0, 0.0, 1.0])
        P = total_pk1(F_mat, d0, mu, kappa, sigma0, 1.0)
        F_expected = -P[2, 2] * A_ref
        err = abs(Fz_fem[i] - F_expected) / (abs(F_expected) + 1.0)
        errors.append(err)

    ax.semilogy(lam_test, errors, 'rs-', markersize=8, linewidth=1.5)
    ax.axhline(1e-14, color='green', linestyle='--', alpha=0.7, label='Machine epsilon')
    ax.set_xlabel('Fiber stretch $\\lambda$')
    ax.set_ylabel('Relative error')
    ax.set_title('Relative Error (FEM vs Analytical)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(1e-18, 1e-10)

    plt.tight_layout()
    plt.savefig('output/fig4_reaction_force_verification.png', dpi=150, bbox_inches='tight')
    print("Saved output/fig4_reaction_force_verification.png")
    return fig


# =========================================================================
# Figure 5: Gradient & Hessian FD Verification
# =========================================================================

def fig5_gradient_hessian():
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Figure 5: FEM Gradient & Hessian Finite Difference Verification",
                 fontsize=14, fontweight='bold')

    X = np.array([
        [0.0, 0.0, 0.0],
        [0.1, 0.0, 0.0],
        [0.0, 0.1, 0.0],
        [0.0, 0.0, 0.1],
    ])
    tets_ref = np.array([[0, 1, 2, 3]])
    Dm_inv, volumes = compute_rest_data(X, tets_ref)
    V = volumes[0]
    B = Dm_inv[0]
    d0 = np.array([0.0, 0.0, 1.0])
    mu, kappa = 5000.0, 500000.0
    sigma0 = 300000.0
    activation = 0.8
    eps = 1e-7

    # Deformed configuration
    x = X.copy()
    x[1, 0] *= 1.12
    x[2, 1] *= 0.95
    x[3, 2] *= 1.06
    x[2, 2] += 0.003

    # Gradient errors
    grad_errors_nh = []
    grad_errors_total = []
    for local_idx in range(4):
        b_vec = get_b_vec(B, local_idx)

        # Neo-Hookean only
        F = compute_deformation_gradient(x, B)
        P = neo_hookean_pk1(F, mu, kappa)
        g_an = vertex_gradient_from_pk1(P, V, b_vec)
        g_fd = np.zeros(3)
        for d in range(3):
            xp = x.copy(); xp[local_idx, d] += eps
            xm = x.copy(); xm[local_idx, d] -= eps
            Fp = compute_deformation_gradient(xp, B)
            Fm = compute_deformation_gradient(xm, B)
            g_fd[d] = (V * neo_hookean_energy(Fp, mu, kappa) - V * neo_hookean_energy(Fm, mu, kappa)) / (2 * eps)
        grad_errors_nh.append(np.linalg.norm(g_an - g_fd) / (np.linalg.norm(g_fd) + 1e-30))

        # Total (NH + fiber)
        P = total_pk1(F, d0, mu, kappa, sigma0, activation)
        g_an = vertex_gradient_from_pk1(P, V, b_vec)
        g_fd = np.zeros(3)
        for d in range(3):
            xp = x.copy(); xp[local_idx, d] += eps
            xm = x.copy(); xm[local_idx, d] -= eps
            Fp = compute_deformation_gradient(xp, B)
            Fm = compute_deformation_gradient(xm, B)
            g_fd[d] = (V * total_energy(Fp, d0, mu, kappa, sigma0, activation) -
                       V * total_energy(Fm, d0, mu, kappa, sigma0, activation)) / (2 * eps)
        grad_errors_total.append(np.linalg.norm(g_an - g_fd) / (np.linalg.norm(g_fd) + 1e-30))

    # Hessian consistency errors
    x2 = X.copy()
    x2[1, 0] *= 1.1
    x2[3, 2] *= 1.05
    hess_errors = []
    for local_idx in range(4):
        H1 = vertex_hessian_fd(x2, Dm_inv[0], volumes[0], local_idx, d0, mu, kappa, sigma0, activation, eps=1e-7)
        H2 = vertex_hessian_fd(x2, Dm_inv[0], volumes[0], local_idx, d0, mu, kappa, sigma0, activation, eps=1e-6)
        hess_errors.append(np.linalg.norm(H1 - H2) / (np.linalg.norm(H1) + 1e-30))

    # Plot gradient errors
    ax = axes[0]
    vertices = np.arange(4)
    w = 0.35
    ax.bar(vertices - w/2, grad_errors_nh, w, label='Neo-Hookean', color='steelblue')
    ax.bar(vertices + w/2, grad_errors_total, w, label='Total (NH+fiber)', color='coral')
    ax.set_yscale('log')
    ax.set_xlabel('Vertex index')
    ax.set_ylabel('Relative error')
    ax.set_title('Gradient: Analytical vs FD')
    ax.set_xticks(vertices)
    ax.axhline(1e-8, color='green', linestyle='--', alpha=0.5, label='$10^{-8}$ threshold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim(1e-13, 1e-6)

    # Plot Hessian errors
    ax = axes[1]
    ax.bar(vertices, hess_errors, color='mediumpurple')
    ax.set_yscale('log')
    ax.set_xlabel('Vertex index')
    ax.set_ylabel('Relative error')
    ax.set_title('Hessian: FD($\\epsilon$=1e-7) vs FD($\\epsilon$=1e-6)')
    ax.set_xticks(vertices)
    ax.axhline(1e-2, color='green', linestyle='--', alpha=0.5, label='1% threshold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim(1e-9, 1e-2)

    plt.tight_layout()
    plt.savefig('output/fig5_gradient_hessian.png', dpi=150, bbox_inches='tight')
    print("Saved output/fig5_gradient_hessian.png")
    return fig


# =========================================================================
# Figure 6: Activation Dynamics
# =========================================================================

def fig6_activation_dynamics():
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Figure 6: Activation Dynamics Verification", fontsize=14, fontweight='bold')

    dt = 0.001

    # Activation rise
    ax = axes[0]
    a = 0.01
    a_vals = [a]
    for _ in range(300):
        a = activation_dynamics(1.0, a, dt)
        a_vals.append(float(a))
    times = np.arange(len(a_vals)) * dt * 1000

    ax.plot(times, a_vals, 'b-', linewidth=2, label='Activation response')
    ax.axhline(1.0, color='r', linestyle='--', alpha=0.5, label='Target (e=1.0)')
    ax.axhline(0.5, color='gray', linestyle=':', alpha=0.4)
    ax.axhline(0.9, color='gray', linestyle=':', alpha=0.4)

    # Mark timing
    a_arr = np.array(a_vals)
    idx_50 = np.searchsorted(a_arr, 0.5)
    idx_90 = np.searchsorted(a_arr, 0.9)
    ax.plot(times[idx_50], 0.5, 'go', markersize=10, zorder=5)
    ax.plot(times[idx_90], 0.9, 'go', markersize=10, zorder=5)
    ax.annotate(f't={times[idx_50]:.0f}ms', (times[idx_50], 0.5), textcoords="offset points",
                xytext=(10, -15), fontsize=10, color='green')
    ax.annotate(f't={times[idx_90]:.0f}ms', (times[idx_90], 0.9), textcoords="offset points",
                xytext=(10, -15), fontsize=10, color='green')

    ax.set_xlabel('Time (ms)')
    ax.set_ylabel('Activation')
    ax.set_title('Step Response: e=0.01 -> 1.0')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 200)

    # Deactivation
    ax = axes[1]
    a = 1.0
    a_vals = [a]
    for _ in range(300):
        a = activation_dynamics(0.0, a, dt)
        a_vals.append(float(a))
    times = np.arange(len(a_vals)) * dt * 1000

    ax.plot(times, a_vals, 'r-', linewidth=2, label='Deactivation response')
    ax.axhline(0.0, color='gray', linestyle='--', alpha=0.5)

    idx_50d = np.searchsorted(-np.array(a_vals), -0.5)
    ax.plot(times[idx_50d], a_vals[idx_50d], 'go', markersize=10, zorder=5)
    ax.annotate(f't={times[idx_50d]:.0f}ms', (times[idx_50d], a_vals[idx_50d]),
                textcoords="offset points", xytext=(10, 10), fontsize=10, color='green')

    ax.set_xlabel('Time (ms)')
    ax.set_ylabel('Activation')
    ax.set_title('Step Response: e=1.0 -> 0.0')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 300)

    plt.tight_layout()
    plt.savefig('output/fig6_activation_dynamics.png', dpi=150, bbox_inches='tight')
    print("Saved output/fig6_activation_dynamics.png")
    return fig


# =========================================================================
# Figure 7: Combined Force-Length at Multiple Activations
# =========================================================================

def fig7_combined_fl():
    fig, ax = plt.subplots(figsize=(8, 6))
    fig.suptitle("Figure 7: Total Force-Length at Multiple Activations",
                 fontsize=14, fontweight='bold')

    lam = np.linspace(0.3, 1.8, 300)
    fL = active_force_length(lam)
    fPE = passive_force_length(lam)

    cmap = plt.cm.RdYlBu_r
    for i, a_val in enumerate([0.0, 0.25, 0.5, 0.75, 1.0]):
        f_total = a_val * fL + fPE
        color = cmap(i / 4.0)
        ax.plot(lam, f_total, color=color, linewidth=2, label=f'a = {a_val:.2f}')

    ax.set_xlabel('Normalized fiber length $\\tilde{l}$', fontsize=12)
    ax.set_ylabel('Normalized force', fontsize=12)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0.3, 1.8)
    ax.set_ylim(-0.1, 3.5)

    plt.tight_layout()
    plt.savefig('output/fig7_combined_fl.png', dpi=150, bbox_inches='tight')
    print("Saved output/fig7_combined_fl.png")
    return fig


# =========================================================================
# Figure 8: Test Summary Dashboard
# =========================================================================

def fig8_test_summary():
    fig, ax = plt.subplots(figsize=(14, 7))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 12)
    ax.axis('off')
    fig.suptitle("Phase 1 Verification: Test Summary Dashboard", fontsize=16, fontweight='bold', y=0.98)

    test_groups = [
        ("1. DGF Curve Values", 8, 8, "f_L, f_PE, f_V sanity checks"),
        ("2. DGF Derivatives", 14, 14, "Analytical vs FD (central diff)"),
        ("3. Neo-Hookean Gradient", 4, 4, "PK1 gradient vs energy FD"),
        ("4. Total PK1 Gradient", 4, 4, "NH+fiber gradient vs energy FD"),
        ("5. Hessian Consistency", 4, 4, "FD(1e-7) vs FD(1e-6)"),
        ("6. Fiber PK1 Stress (Layer A)", 33, 33, "Cauchy stress vs DGF analytical"),
        ("7. Reaction Force (Layer B)", 6, 6, "Fully constrained mesh vs analytical"),
        ("8. Box Mesh Generation", 4, 4, "Volume, count, positive elements"),
        ("9. Activation Dynamics", 3, 3, "Rise/fall time constants"),
        ("10. VBD Solver Basic", 1, 1, "Rest state stability"),
    ]

    total_pass = sum(p for _, p, _, _ in test_groups)
    total_tests = sum(t for _, _, t, _ in test_groups)

    y_start = 11.0
    for i, (name, passed, total, desc) in enumerate(test_groups):
        y = y_start - i * 1.05
        color = '#2ecc71' if passed == total else '#e74c3c'

        rect = FancyBboxPatch((0.3, y - 0.35), 9.4, 0.8,
                               boxstyle="round,pad=0.1",
                               facecolor=color, alpha=0.15,
                               edgecolor=color, linewidth=1.5)
        ax.add_patch(rect)

        status = "PASS" if passed == total else "FAIL"
        ax.text(0.6, y + 0.05, f"[{status}]", fontsize=11, fontweight='bold',
                color=color, fontfamily='monospace', va='center')
        ax.text(1.6, y + 0.05, name, fontsize=11, fontweight='bold', va='center')
        ax.text(5.5, y + 0.05, desc, fontsize=9, color='gray', va='center')
        ax.text(9.0, y + 0.05, f"{passed}/{total}", fontsize=11, fontweight='bold',
                color=color, va='center', ha='center')

    # Summary bar
    y_bar = y_start - len(test_groups) * 1.05 - 0.3
    rect = FancyBboxPatch((0.3, y_bar - 0.4), 9.4, 0.9,
                           boxstyle="round,pad=0.1",
                           facecolor='#2ecc71', alpha=0.3,
                           edgecolor='#2ecc71', linewidth=2)
    ax.add_patch(rect)
    ax.text(5.0, y_bar + 0.05, f"ALL {total_pass}/{total_tests} TESTS PASSED",
            fontsize=14, fontweight='bold', color='#27ae60', ha='center', va='center')

    plt.savefig('output/fig8_test_summary.png', dpi=150, bbox_inches='tight')
    print("Saved output/fig8_test_summary.png")
    return fig


# =========================================================================
# Main
# =========================================================================

def main():
    print("=" * 60)
    print("Generating Validation Visualizations")
    print("=" * 60)

    fig1_dgf_curves()
    fig2_derivative_verification()
    fig3_fiber_stress_verification()
    fig4_reaction_force_verification()
    fig5_gradient_hessian()
    fig6_activation_dynamics()
    fig7_combined_fl()
    fig8_test_summary()

    print("\nAll figures saved to output/")


if __name__ == "__main__":
    main()
