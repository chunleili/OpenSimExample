"""VBD (Vertex Block Descent) soft body solver with SNH + DeGroote-Fregly 2016 muscle fiber.

Single-file Warp-based implementation for muscle simulation.
Coordinate system: Y-up, gravity = (0, -9.81, 0), muscle axis = Y.

References:
  - Smith et al. 2018 (Stable Neo-Hookean)
  - De Groote et al. 2016 (muscle curves)
  - NVIDIA Newton VBD solver patterns
"""

import warp as wp
import numpy as np


# ============================================================================
# DGF 2016 constants
# ============================================================================
# Active force-length curve: 3 Gaussian-like terms
b11, b21, b31, b41 = 0.8150671134243542, 1.055033428970575, 0.162384573599574, 0.063303448465465
b12, b22, b32, b42 = 0.433004984392647, 0.716775413397760, -0.029947116970696, 0.200356847296188
b13, b23, b33, b43 = 0.1, 1.0, 0.353553390593274, 0.0
# Passive force-length
KPE = 4.0

# ============================================================================
# NumPy helper functions for DGF curves
# ============================================================================
# Force-velocity curve parameters
d1_fv = -0.3211346127989808
d2_fv = -8.149
d3_fv = -0.374
d4_fv = 0.8825327733249912


def _gaussian_like_np(x, b1, b2, b3, b4):
    return b1 * np.exp(-0.5 * (x - b2) ** 2 / (b3 + b4 * x) ** 2)


def _gaussian_like_deriv_np(x, b1, b2, b3, b4):
    s = b3 + b4 * x
    return (b1 * np.exp(-(b2 - x) ** 2 / (2.0 * s ** 2))
            * (b2 - x) * (b3 + b2 * b4)) / s ** 3


def active_force_length(l_norm, scale=1.0):
    """Active force-length multiplier f_L(l~)."""
    l_norm = np.asarray(l_norm, dtype=float)
    x = (l_norm - 1.0) / scale + 1.0
    return (_gaussian_like_np(x, b11, b21, b31, b41)
            + _gaussian_like_np(x, b12, b22, b32, b42)
            + _gaussian_like_np(x, b13, b23, b33, b43))


def active_force_length_deriv(l_norm, scale=1.0):
    """Derivative df_L / dl~."""
    l_norm = np.asarray(l_norm, dtype=float)
    x = (l_norm - 1.0) / scale + 1.0
    return (1.0 / scale) * (
        _gaussian_like_deriv_np(x, b11, b21, b31, b41)
        + _gaussian_like_deriv_np(x, b12, b22, b32, b42)
        + _gaussian_like_deriv_np(x, b13, b23, b33, b43))


def passive_force_length(l_norm, e0=0.6, min_norm_fiber_length=0.2):
    """Passive force-length multiplier f_PE(l~)."""
    l_norm = np.asarray(l_norm, dtype=float)
    offset = np.exp(KPE * (min_norm_fiber_length - 1.0) / e0)
    denom = np.exp(KPE) - offset
    exponent = np.clip(KPE * (l_norm - 1.0) / e0, -50.0, 50.0)
    return (np.exp(exponent) - offset) / denom


def passive_force_length_deriv(l_norm, e0=0.6, min_norm_fiber_length=0.2):
    """Derivative df_PE / dl~."""
    l_norm = np.asarray(l_norm, dtype=float)
    offset = np.exp(KPE * (min_norm_fiber_length - 1.0) / e0)
    denom = np.exp(KPE) - offset
    exponent = np.clip(KPE * (l_norm - 1.0) / e0, -50.0, 50.0)
    return (KPE / e0) * np.exp(exponent) / denom


def force_velocity(v_norm):
    """Force-velocity multiplier f_V(v~)."""
    v_norm = np.asarray(v_norm, dtype=float)
    inner = d2_fv * v_norm + d3_fv
    return d1_fv * np.log(inner + np.sqrt(inner ** 2 + 1.0)) + d4_fv


def force_velocity_inverse(fv):
    """Inverse of force-velocity curve: v~ = f_V^{-1}(f_V)."""
    fv = np.asarray(fv, dtype=float)
    return (np.sinh((fv - d4_fv) / d1_fv) - d3_fv) / d2_fv


def activation_dynamics(excitation, activation, dt,
                        tau_a=0.015, tau_d=0.060, smoothing=10.0):
    """Advance activation by one time step (implicit Euler).

    da/dt = (e - a) / tau(e, a)
    tau = tau_a + (tau_d - tau_a) * 0.5 * (1 - tanh(smoothing * (e - a)))
    """
    e = np.asarray(excitation, dtype=float)
    a = np.asarray(activation, dtype=float)
    sigma = 0.5 * (1.0 + np.tanh(smoothing * (e - a)))
    tau = tau_a * sigma + tau_d * (1.0 - sigma)
    a_new = (a + dt * e / tau) / (1.0 + dt / tau)
    return np.clip(a_new, 0.0, 1.0)


# Backward-compatible aliases
_afl_np = active_force_length
_pfl_np = passive_force_length

# ============================================================================
# Warp init
# ============================================================================
wp.init()
wp.set_module_options({"enable_backward": False})

# ============================================================================
# Custom types
# ============================================================================

class ParticleFlags:
    ACTIVE = 1 << 0

class vec9(wp.types.vector(length=9, dtype=wp.float32)):
    pass

class mat99(wp.types.matrix(shape=(9, 9), dtype=wp.float32)):
    pass

@wp.struct
class ParticleForceElementAdjacencyInfo:
    v_adj_faces: wp.array(dtype=int)
    v_adj_faces_offsets: wp.array(dtype=int)
    v_adj_edges: wp.array(dtype=int)
    v_adj_edges_offsets: wp.array(dtype=int)
    v_adj_springs: wp.array(dtype=int)
    v_adj_springs_offsets: wp.array(dtype=int)
    v_adj_tets: wp.array(dtype=int)
    v_adj_tets_offsets: wp.array(dtype=int)

# ============================================================================
# Adjacency accessors
# ============================================================================

@wp.func
def get_vertex_num_adjacent_tets(adjacency: ParticleForceElementAdjacencyInfo, vertex: wp.int32):
    return (adjacency.v_adj_tets_offsets[vertex + 1] - adjacency.v_adj_tets_offsets[vertex]) >> 1

@wp.func
def get_vertex_adjacent_tet_id_order(adjacency: ParticleForceElementAdjacencyInfo, vertex: wp.int32, tet: wp.int32):
    offset = adjacency.v_adj_tets_offsets[vertex]
    return adjacency.v_adj_tets[offset + tet * 2], adjacency.v_adj_tets[offset + tet * 2 + 1]

# ============================================================================
# Cofactor utilities (from example_vbd.py)
# ============================================================================

@wp.func
def compute_cofactor(F: wp.mat33) -> wp.mat33:
    F11, F21, F31 = F[0, 0], F[1, 0], F[2, 0]
    F12, F22, F32 = F[0, 1], F[1, 1], F[2, 1]
    F13, F23, F33 = F[0, 2], F[1, 2], F[2, 2]
    return wp.mat33(
        F22 * F33 - F23 * F32, F23 * F31 - F21 * F33, F21 * F32 - F22 * F31,
        F13 * F32 - F12 * F33, F11 * F33 - F13 * F31, F12 * F31 - F11 * F32,
        F12 * F23 - F13 * F22, F13 * F21 - F11 * F23, F11 * F22 - F12 * F21,
    )

@wp.func
def compute_cofactor_derivative(F: wp.mat33, scale: float) -> mat99:
    F11, F21, F31 = F[0, 0], F[1, 0], F[2, 0]
    F12, F22, F32 = F[0, 1], F[1, 1], F[2, 1]
    F13, F23, F33 = F[0, 2], F[1, 2], F[2, 2]
    return mat99(
        0.0, 0.0, 0.0, 0.0, scale*F33, -scale*F23, 0.0, -scale*F32, scale*F22,
        0.0, 0.0, 0.0, -scale*F33, 0.0, scale*F13, scale*F32, 0.0, -scale*F12,
        0.0, 0.0, 0.0, scale*F23, -scale*F13, 0.0, -scale*F22, scale*F12, 0.0,
        0.0, -scale*F33, scale*F23, 0.0, 0.0, 0.0, 0.0, scale*F31, -scale*F21,
        scale*F33, 0.0, -scale*F13, 0.0, 0.0, 0.0, -scale*F31, 0.0, scale*F11,
        -scale*F23, scale*F13, 0.0, 0.0, 0.0, 0.0, scale*F21, -scale*F11, 0.0,
        0.0, scale*F32, -scale*F22, 0.0, -scale*F31, scale*F21, 0.0, 0.0, 0.0,
        -scale*F32, 0.0, scale*F12, scale*F31, 0.0, -scale*F11, 0.0, 0.0, 0.0,
        scale*F22, -scale*F12, 0.0, -scale*F21, scale*F11, 0.0, 0.0, 0.0, 0.0,
    )

@wp.func
def assemble_tet_vertex_force_and_hessian(
    dE_dF: vec9, H: mat99, m1: float, m2: float, m3: float,
):
    f = wp.vec3(
        -(dE_dF[0] * m1 + dE_dF[3] * m2 + dE_dF[6] * m3),
        -(dE_dF[1] * m1 + dE_dF[4] * m2 + dE_dF[7] * m3),
        -(dE_dF[2] * m1 + dE_dF[5] * m2 + dE_dF[8] * m3),
    )
    h = wp.mat33()
    h[0, 0] += (m1 * (H[0, 0] * m1 + H[3, 0] * m2 + H[6, 0] * m3)
                + m2 * (H[0, 3] * m1 + H[3, 3] * m2 + H[6, 3] * m3)
                + m3 * (H[0, 6] * m1 + H[3, 6] * m2 + H[6, 6] * m3))
    h[1, 0] += (m1 * (H[1, 0] * m1 + H[4, 0] * m2 + H[7, 0] * m3)
                + m2 * (H[1, 3] * m1 + H[4, 3] * m2 + H[7, 3] * m3)
                + m3 * (H[1, 6] * m1 + H[4, 6] * m2 + H[7, 6] * m3))
    h[2, 0] += (m1 * (H[2, 0] * m1 + H[5, 0] * m2 + H[8, 0] * m3)
                + m2 * (H[2, 3] * m1 + H[5, 3] * m2 + H[8, 3] * m3)
                + m3 * (H[2, 6] * m1 + H[5, 6] * m2 + H[8, 6] * m3))
    h[0, 1] += (m1 * (H[0, 1] * m1 + H[3, 1] * m2 + H[6, 1] * m3)
                + m2 * (H[0, 4] * m1 + H[3, 4] * m2 + H[6, 4] * m3)
                + m3 * (H[0, 7] * m1 + H[3, 7] * m2 + H[6, 7] * m3))
    h[1, 1] += (m1 * (H[1, 1] * m1 + H[4, 1] * m2 + H[7, 1] * m3)
                + m2 * (H[1, 4] * m1 + H[4, 4] * m2 + H[7, 4] * m3)
                + m3 * (H[1, 7] * m1 + H[4, 7] * m2 + H[7, 7] * m3))
    h[2, 1] += (m1 * (H[2, 1] * m1 + H[5, 1] * m2 + H[8, 1] * m3)
                + m2 * (H[2, 4] * m1 + H[5, 4] * m2 + H[8, 4] * m3)
                + m3 * (H[2, 7] * m1 + H[5, 7] * m2 + H[8, 7] * m3))
    h[0, 2] += (m1 * (H[0, 2] * m1 + H[3, 2] * m2 + H[6, 2] * m3)
                + m2 * (H[0, 5] * m1 + H[3, 5] * m2 + H[6, 5] * m3)
                + m3 * (H[0, 8] * m1 + H[3, 8] * m2 + H[6, 8] * m3))
    h[1, 2] += (m1 * (H[1, 2] * m1 + H[4, 2] * m2 + H[7, 2] * m3)
                + m2 * (H[1, 5] * m1 + H[4, 5] * m2 + H[7, 5] * m3)
                + m3 * (H[1, 8] * m1 + H[4, 8] * m2 + H[7, 8] * m3))
    h[2, 2] += (m1 * (H[2, 2] * m1 + H[5, 2] * m2 + H[8, 2] * m3)
                + m2 * (H[2, 5] * m1 + H[5, 5] * m2 + H[8, 5] * m3)
                + m3 * (H[2, 8] * m1 + H[5, 8] * m2 + H[8, 8] * m3))
    return f, h

# ============================================================================
# Section 2: DGF Warp functions + combined SNH+Fiber kernel
# ============================================================================

@wp.func
def gaussian_like(x: float, b1: float, b2: float, b3: float, b4: float) -> float:
    s = b3 + b4 * x
    return b1 * wp.exp(-0.5 * (x - b2) * (x - b2) / (s * s))

@wp.func
def active_force_length_wp(l_norm: float) -> float:
    return (gaussian_like(l_norm, b11, b21, b31, b41)
            + gaussian_like(l_norm, b12, b22, b32, b42)
            + gaussian_like(l_norm, b13, b23, b33, b43))

@wp.func
def passive_force_length_wp(l_norm: float) -> float:
    e0 = 0.6
    min_nl = 0.2
    offset = wp.exp(KPE * (min_nl - 1.0) / e0)
    denom = wp.exp(KPE) - offset
    exponent = wp.clamp(KPE * (l_norm - 1.0) / e0, -50.0, 50.0)
    return (wp.exp(exponent) - offset) / denom

@wp.func
def force_velocity_wp(v_norm: float) -> float:
    v_clamped = wp.clamp(v_norm, -1.0, 1.0)
    inner = d2_fv * v_clamped + d3_fv
    return d1_fv * wp.log(inner + wp.sqrt(inner * inner + 1.0)) + d4_fv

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
    fiber_dir: wp.vec3,
    sigma0: float,
    activation: float,
    fiber_length_prev: wp.array(dtype=float),
    v_max: float,
) -> tuple[wp.vec3, wp.mat33]:
    # ============ Get Vertices ============
    v0 = pos[tet_indices[tet_id, 0]]
    v1 = pos[tet_indices[tet_id, 1]]
    v2 = pos[tet_indices[tet_id, 2]]
    v3 = pos[tet_indices[tet_id, 3]]

    rest_volume = 1.0 / (wp.determinant(Dm_inv) * 6.0)

    # ============ Deformation Gradient ============
    Ds = wp.matrix_from_cols(v1 - v0, v2 - v0, v3 - v0)
    F = Ds * Dm_inv

    # ============ Flatten F to vec9 ============
    f = vec9(
        F[0, 0], F[1, 0], F[2, 0],
        F[0, 1], F[1, 1], F[2, 1],
        F[0, 2], F[1, 2], F[2, 2],
    )

    # ============ SNH quantities ============
    J = wp.determinant(F)
    lmbd_safe = wp.sign(lmbd) * wp.max(wp.abs(lmbd), 1.0e-6)
    alpha = 1.0 + mu / lmbd_safe
    cof = compute_cofactor(F)
    cof_vec = vec9(
        cof[0, 0], cof[1, 0], cof[2, 0],
        cof[0, 1], cof[1, 1], cof[2, 1],
        cof[0, 2], cof[1, 2], cof[2, 2],
    )

    # ============ SNH Stress (PK1 in vec9) ============
    P_vec = rest_volume * (mu * f + lmbd * (J - alpha) * cof_vec)

    # ============ SNH Hessian ============
    H = (mu * wp.identity(n=9, dtype=float)
         + lmbd * wp.outer(cof_vec, cof_vec)
         + compute_cofactor_derivative(F, lmbd * (J - alpha)))
    H = rest_volume * H

    # ============ Fiber contribution ============
    if sigma0 > 0.0:
        # Fd0 = F * fiber_dir
        Fd0 = F * fiber_dir
        l_tilde = wp.length(Fd0)
        l_tilde = wp.max(l_tilde, 1.0e-8)

        fL = active_force_length_wp(l_tilde)
        fPE = passive_force_length_wp(l_tilde)

        # Force-velocity from finite-difference.
        # fV is recomputed each VBD iteration from evolving l_tilde against
        # the start-of-step snapshot l_prev (semi-implicit treatment).
        l_prev = fiber_length_prev[tet_id]
        v_norm = wp.clamp((l_tilde - l_prev) / (dt * v_max), -1.0, 1.0)
        fV = force_velocity_wp(v_norm)

        f_total = sigma0 * (activation * fL * fV + fPE)

        # PK1_fiber = (f_total / l_tilde) * outer(Fd0, d0)
        # Flatten to vec9: P_fiber[col][row] pattern
        scale_fiber = rest_volume * f_total / l_tilde
        d0 = fiber_dir
        # outer(Fd0, d0) has element [i,j] = Fd0[i] * d0[j]
        # vec9 layout: col0=[0,1,2], col1=[3,4,5], col2=[6,7,8]
        P_vec = P_vec + vec9(
            scale_fiber * Fd0[0] * d0[0], scale_fiber * Fd0[1] * d0[0], scale_fiber * Fd0[2] * d0[0],
            scale_fiber * Fd0[0] * d0[1], scale_fiber * Fd0[1] * d0[1], scale_fiber * Fd0[2] * d0[1],
            scale_fiber * Fd0[0] * d0[2], scale_fiber * Fd0[1] * d0[2], scale_fiber * Fd0[2] * d0[2],
        )

        # H_fiber = (sigma0 / (2*l_tilde)) * (a*fL + fPE) * kron(outer(d0,d0), I3)
        # kron(outer(d0,d0), I3) in 9x9: block (3j+r, 3k+c) = d0[j]*d0[k] * delta(r,c)
        # In our vec9 layout col-major: index = 3*col + row
        # So H_fiber[3*j+r, 3*k+c] = d0[j]*d0[k] * delta(r,c)
        h_scale = rest_volume * f_total / (2.0 * l_tilde)
        for j in range(3):
            for k in range(3):
                dd = h_scale * d0[j] * d0[k]
                for r in range(3):
                    H[3 * j + r, 3 * k + r] = H[3 * j + r, 3 * k + r] + dd

    # ============ Assemble per-vertex force ============
    if v_order == 0:
        m = wp.vec3(
            -(Dm_inv[0, 0] + Dm_inv[1, 0] + Dm_inv[2, 0]),
            -(Dm_inv[0, 1] + Dm_inv[1, 1] + Dm_inv[2, 1]),
            -(Dm_inv[0, 2] + Dm_inv[1, 2] + Dm_inv[2, 2]),
        )
    elif v_order == 1:
        m = wp.vec3(Dm_inv[0, 0], Dm_inv[0, 1], Dm_inv[0, 2])
    elif v_order == 2:
        m = wp.vec3(Dm_inv[1, 0], Dm_inv[1, 1], Dm_inv[1, 2])
    else:
        m = wp.vec3(Dm_inv[2, 0], Dm_inv[2, 1], Dm_inv[2, 2])

    force, hessian = assemble_tet_vertex_force_and_hessian(P_vec, H, m[0], m[1], m[2])

    # ============ Rayleigh Damping ============
    if damping > 0.0:
        inv_dt = 1.0 / dt

        v0_prev = pos_prev[tet_indices[tet_id, 0]]
        v1_prev = pos_prev[tet_indices[tet_id, 1]]
        v2_prev = pos_prev[tet_indices[tet_id, 2]]
        v3_prev = pos_prev[tet_indices[tet_id, 3]]

        Ds_dot = (wp.matrix_from_cols(
            (v1 - v1_prev) - (v0 - v0_prev),
            (v2 - v2_prev) - (v0 - v0_prev),
            (v3 - v3_prev) - (v0 - v0_prev),
        ) * inv_dt)
        F_dot = Ds_dot * Dm_inv
        f_dot = vec9(
            F_dot[0, 0], F_dot[1, 0], F_dot[2, 0],
            F_dot[0, 1], F_dot[1, 1], F_dot[2, 1],
            F_dot[0, 2], F_dot[1, 2], F_dot[2, 2],
        )
        P_damp = damping * (H * f_dot)
        f_damp = wp.vec3(
            -(P_damp[0] * m[0] + P_damp[3] * m[1] + P_damp[6] * m[2]),
            -(P_damp[1] * m[0] + P_damp[4] * m[1] + P_damp[7] * m[2]),
            -(P_damp[2] * m[0] + P_damp[5] * m[1] + P_damp[8] * m[2]),
        )
        force = force + f_damp
        hessian = hessian * (1.0 + damping * inv_dt)

    return force, hessian

# ============================================================================
# Section 3: Solver kernels
# ============================================================================

@wp.kernel
def forward_step(
    dt: float,
    gravity: wp.array(dtype=wp.vec3),
    pos_prev: wp.array(dtype=wp.vec3),
    pos: wp.array(dtype=wp.vec3),
    vel: wp.array(dtype=wp.vec3),
    inv_mass: wp.array(dtype=float),
    external_force: wp.array(dtype=wp.vec3),
    particle_flags: wp.array(dtype=wp.int32),
    inertia_out: wp.array(dtype=wp.vec3),
    displacements_out: wp.array(dtype=wp.vec3),
):
    particle = wp.tid()
    pos_prev[particle] = pos[particle]
    if not particle_flags[particle] & ParticleFlags.ACTIVE or inv_mass[particle] == 0:
        inertia_out[particle] = pos_prev[particle]
        if displacements_out:
            displacements_out[particle] = wp.vec3(0.0, 0.0, 0.0)
        return
    vel_new = vel[particle] + (gravity[0] + external_force[particle] * inv_mass[particle]) * dt
    inertia = pos[particle] + vel_new * dt
    inertia_out[particle] = inertia
    if displacements_out:
        displacements_out[particle] = vel_new * dt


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
    particle_adjacency: ParticleForceElementAdjacencyInfo,
    particle_forces: wp.array(dtype=wp.vec3),
    particle_hessians: wp.array(dtype=wp.mat33),
    tet_fiber_dirs: wp.array(dtype=wp.vec3),
    tet_sigma0: wp.array(dtype=float),
    activation: float,
    fiber_length_prev: wp.array(dtype=float),
    v_max: float,
    # output
    particle_displacements: wp.array(dtype=wp.vec3),
):
    t_id = wp.tid()
    particle_index = particle_ids_in_color[t_id]

    if not particle_flags[particle_index] & ParticleFlags.ACTIVE or mass[particle_index] == 0:
        particle_displacements[particle_index] = wp.vec3(0.0)
        return

    dt_sqr_reciprocal = 1.0 / (dt * dt)

    # Inertia force and hessian
    f = mass[particle_index] * (inertia[particle_index] - pos[particle_index]) * dt_sqr_reciprocal
    h = mass[particle_index] * dt_sqr_reciprocal * wp.identity(n=3, dtype=float)

    if tet_indices:
        num_adj_tets = get_vertex_num_adjacent_tets(particle_adjacency, particle_index)
        for adj_tet_counter in range(num_adj_tets):
            nei_tet_index, vertex_order_on_tet = get_vertex_adjacent_tet_id_order(
                particle_adjacency, particle_index, adj_tet_counter
            )
            if tet_materials[nei_tet_index, 0] > 0.0 or tet_materials[nei_tet_index, 1] > 0.0:
                f_tet, h_tet = evaluate_snh_fiber_force_and_hessian(
                    nei_tet_index,
                    vertex_order_on_tet,
                    pos_prev,
                    pos,
                    tet_indices,
                    tet_poses[nei_tet_index],
                    tet_materials[nei_tet_index, 0],
                    tet_materials[nei_tet_index, 1],
                    tet_materials[nei_tet_index, 2],
                    dt,
                    tet_fiber_dirs[nei_tet_index],
                    tet_sigma0[nei_tet_index],
                    activation,
                    fiber_length_prev,
                    v_max,
                )
                f += f_tet
                h += h_tet

    h = h + particle_hessians[particle_index]
    f = f + particle_forces[particle_index]

    if abs(wp.determinant(h)) > 1.0e-8:
        h_inv = wp.inverse(h)
        particle_displacements[particle_index] = h_inv * f


@wp.kernel
def apply_particle_displacements(
    particle_ids_in_color: wp.array(dtype=wp.int32),
    pos: wp.array(dtype=wp.vec3),
    displacements: wp.array(dtype=wp.vec3),
):
    t_id = wp.tid()
    pid = particle_ids_in_color[t_id]
    pos[pid] = pos[pid] + displacements[pid]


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


@wp.kernel
def update_velocity(
    dt: float,
    pos_prev: wp.array(dtype=wp.vec3),
    pos: wp.array(dtype=wp.vec3),
    vel: wp.array(dtype=wp.vec3),
):
    particle = wp.tid()
    vel[particle] = (pos[particle] - pos_prev[particle]) / dt

# ============================================================================
# Model / State / ModelBuilder / Solver classes
# ============================================================================

class Model:
    def __init__(self, device: str = "cuda:0"):
        self.device = device
        self.particle_count = 0

    def state(self) -> "State":
        return State(self)


class State:
    def __init__(self, model: Model):
        n = model.particle_count
        device = model.device
        self.particle_q = wp.clone(model.particle_q) if n > 0 else wp.zeros(1, dtype=wp.vec3, device=device)
        self.particle_qd = wp.clone(model.particle_qd) if n > 0 else wp.zeros(1, dtype=wp.vec3, device=device)
        self.particle_f = wp.zeros(max(n, 1), dtype=wp.vec3, device=device)


class ModelBuilder:
    def __init__(self):
        self.particle_q = []
        self.particle_qd = []
        self.particle_mass = []
        self.particle_flags = []
        # tetrahedra
        self.tet_indices = []
        self.tet_poses = []
        self.tet_materials = []
        self.tet_fiber_dirs = []
        self.tet_sigma0_list = []

    @property
    def particle_count(self):
        return len(self.particle_q)

    def add_particle(self, pos, vel, mass, flags=None) -> int:
        idx = len(self.particle_q)
        self.particle_q.append(pos)
        self.particle_qd.append(vel)
        self.particle_mass.append(mass)
        self.particle_flags.append(flags if flags is not None else ParticleFlags.ACTIVE)
        return idx

    def add_tetrahedron(self, i, j, k, l, k_mu, k_lambda, k_damp,
                        fiber_dir=(0.0, 1.0, 0.0), sigma0=0.0):
        p = np.array(self.particle_q[i])
        q = np.array(self.particle_q[j])
        r = np.array(self.particle_q[k])
        s = np.array(self.particle_q[l])
        Dm = np.column_stack([q - p, r - p, s - p])
        volume = np.linalg.det(Dm) / 6.0
        if volume <= 0.0:
            print(f"Warning: inverted/degenerate tet (vol={volume:.3e}), skipping")
        else:
            inv_Dm = np.linalg.inv(Dm)
            self.tet_indices.append((i, j, k, l))
            self.tet_poses.append(inv_Dm.tolist())
            self.tet_materials.append((k_mu, k_lambda, k_damp))
            self.tet_fiber_dirs.append(tuple(fiber_dir))
            self.tet_sigma0_list.append(sigma0)
        return volume

    def finalize(self, device: str = "cuda:0") -> Model:
        n = self.particle_count
        m = Model(device)
        m.particle_count = n

        m.particle_q = wp.array(self.particle_q, dtype=wp.vec3, device=device)
        m.particle_qd = wp.array(self.particle_qd, dtype=wp.vec3, device=device)

        ms = np.array(self.particle_mass, dtype=np.float32)
        inv_ms = np.divide(1.0, ms, out=np.zeros_like(ms), where=ms != 0.0)
        m.particle_mass = wp.array(ms, dtype=wp.float32, device=device)
        m.particle_inv_mass = wp.array(inv_ms, dtype=wp.float32, device=device)
        m.particle_flags = wp.array([int(f) for f in self.particle_flags], dtype=wp.int32, device=device)

        if len(self.tet_indices) > 0:
            m.tet_indices = wp.array(self.tet_indices, dtype=wp.int32, device=device)
            m.tet_poses = wp.array(self.tet_poses, dtype=wp.mat33, device=device)
            m.tet_materials = wp.array(self.tet_materials, dtype=wp.float32, device=device)
            m.tet_fiber_dirs = wp.array(self.tet_fiber_dirs, dtype=wp.vec3, device=device)
            m.tet_sigma0 = wp.array(self.tet_sigma0_list, dtype=wp.float32, device=device)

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
        else:
            m.tet_indices = None
            m.tet_poses = None
            m.tet_materials = None
            m.tet_fiber_dirs = None
            m.tet_sigma0 = None
            m.tet_fiber_length_prev = None

        m.particle_adjacency = self._build_adjacency(n, device)
        m.particle_color_groups = []

        m.gravity = wp.array([wp.vec3(0.0, -9.81, 0.0)], dtype=wp.vec3, device=device)

        # Scratch buffers
        m.particle_q_prev = wp.zeros(n, dtype=wp.vec3, device=device)
        m.inertia = wp.zeros(n, dtype=wp.vec3, device=device)
        m.particle_displacements = wp.zeros(n, dtype=wp.vec3, device=device)
        m.particle_forces = wp.zeros(n, dtype=wp.vec3, device=device)
        m.particle_hessians = wp.zeros(n, dtype=wp.mat33, device=device)

        return m

    def _build_adjacency(self, n, device):
        adj = ParticleForceElementAdjacencyInfo()
        adj_lists = [[] for _ in range(n)]
        for tet_id, (i, j, k, l) in enumerate(self.tet_indices):
            adj_lists[i].append((tet_id, 0))
            adj_lists[j].append((tet_id, 1))
            adj_lists[k].append((tet_id, 2))
            adj_lists[l].append((tet_id, 3))

        tet_flat = []
        tet_offsets = [0]
        for v in range(n):
            for tet_id, order in adj_lists[v]:
                tet_flat.append(tet_id)
                tet_flat.append(order)
            tet_offsets.append(len(tet_flat))

        adj.v_adj_tets = wp.array(tet_flat if tet_flat else [0], dtype=wp.int32, device=device)
        adj.v_adj_tets_offsets = wp.array(tet_offsets, dtype=wp.int32, device=device)

        empty_flat = wp.zeros(1, dtype=wp.int32, device=device)
        empty_offsets = wp.zeros(n + 1, dtype=wp.int32, device=device)
        adj.v_adj_faces = empty_flat
        adj.v_adj_faces_offsets = empty_offsets
        adj.v_adj_edges = empty_flat
        adj.v_adj_edges_offsets = wp.clone(empty_offsets)
        adj.v_adj_springs = empty_flat
        adj.v_adj_springs_offsets = wp.clone(empty_offsets)
        return adj

    def add_soft_cylinder(self, length, radius, n_axial=6, n_radial=2, n_circ=8,
                          mu=1e5, lmbd=1e5, k_damp=0.1, sigma0=0.0, density=1000.0,
                          fix_top=True, ball_mass=0.0):
        """Add a soft cylinder along Y axis. Returns (top_ids, bottom_ids)."""
        nodes, tets = generate_cylinder_mesh_y(length, radius, n_axial, n_radial, n_circ)
        start = self.particle_count

        # Identify top/bottom by Y coordinate
        y_coords = nodes[:, 1]
        y_min, y_max = y_coords.min(), y_coords.max()
        eps = 1e-6 * length
        top_mask = np.abs(y_coords - y_max) < eps
        bottom_mask = np.abs(y_coords - y_min) < eps

        # Estimate per-vertex mass from density and total volume
        # Simple: total_volume * density / n_vertices
        total_vol = np.pi * radius**2 * length
        mass_per_vertex = total_vol * density / len(nodes)

        top_ids = []
        bottom_ids = []
        for vi, node in enumerate(nodes):
            if fix_top and top_mask[vi]:
                m = 0.0  # fixed
            else:
                m = mass_per_vertex
            pid = self.add_particle(
                pos=(float(node[0]), float(node[1]), float(node[2])),
                vel=(0.0, 0.0, 0.0),
                mass=m,
            )
            if top_mask[vi]:
                top_ids.append(pid)
            if bottom_mask[vi]:
                bottom_ids.append(pid)

        # Distribute ball_mass to bottom vertices
        if ball_mass > 0.0 and len(bottom_ids) > 0:
            extra = ball_mass / len(bottom_ids)
            for pid in bottom_ids:
                self.particle_mass[pid] += extra

        # Add tets
        fiber_dir = (0.0, 1.0, 0.0)  # Y-axis
        for tet in tets:
            i, j, k, l = int(tet[0]) + start, int(tet[1]) + start, int(tet[2]) + start, int(tet[3]) + start
            self.add_tetrahedron(i, j, k, l, mu, lmbd, k_damp,
                                 fiber_dir=fiber_dir, sigma0=sigma0)

        return top_ids, bottom_ids


# ============================================================================
# Graph coloring 
# ============================================================================

def build_mcs_coloring(model, tet_indices_list):
    """MCS graph coloring for Gauss-Seidel parallel VBD.

    Uses the MCS algorithm from graph_coloring module, which typically produces
    30-50% fewer colors than simple greedy coloring.
    """
    from .graph_coloring import (
        construct_tetmesh_graph_edges,
        color_graph,
        ColoringAlgorithm,
    )

    n = model.particle_count
    tet_np = np.array(tet_indices_list, dtype=np.int32)
    edges_np = construct_tetmesh_graph_edges(tet_np, tet_active_mask=None)
    edge_indices_wp = wp.array(edges_np, dtype=int, device="cpu")

    color_groups = color_graph(
        n, edge_indices_wp,
        balance_colors=True,
        algorithm=ColoringAlgorithm.MCS,
    )

    model.particle_color_groups = [
        wp.array(g, dtype=wp.int32, device=model.device) for g in color_groups if len(g) > 0
    ]
    print(f"MCS coloring: {n} vertices -> {len(model.particle_color_groups)} colors")


# ============================================================================
# SolverVBD
# ============================================================================

class SolverVBD:
    def __init__(self, model: Model, iterations: int = 20):
        self.model = model
        self.iterations = iterations

    def step(self, state_in: State, state_out: State, dt: float,
             activation: float = 0.0, v_max: float = 10.0):
        """Advance one time step. v_max is in optimal-fiber-lengths/second."""
        model = self.model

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

        # Forward step (inertia prediction)
        wp.launch(
            kernel=forward_step,
            inputs=[
                dt,
                model.gravity,
                model.particle_q_prev,
                state_in.particle_q,
                state_in.particle_qd,
                model.particle_inv_mass,
                state_in.particle_f,
                model.particle_flags,
            ],
            outputs=[model.inertia, model.particle_displacements],
            dim=model.particle_count,
            device=model.device,
        )

        # VBD iterations
        for _iter in range(self.iterations):
            model.particle_forces.zero_()
            model.particle_hessians.zero_()

            for color_group in model.particle_color_groups:
                wp.launch(
                    kernel=solve_elasticity,
                    dim=color_group.size,
                    inputs=[
                        dt,
                        color_group,
                        model.particle_q_prev,
                        state_in.particle_q,
                        model.particle_mass,
                        model.inertia,
                        model.particle_flags,
                        model.tet_indices,
                        model.tet_poses,
                        model.tet_materials,
                        model.particle_adjacency,
                        model.particle_forces,
                        model.particle_hessians,
                        model.tet_fiber_dirs,
                        model.tet_sigma0,
                        activation,
                        model.tet_fiber_length_prev,
                        v_max,
                    ],
                    outputs=[model.particle_displacements],
                    device=model.device,
                )
                wp.launch(
                    kernel=apply_particle_displacements,
                    dim=color_group.size,
                    inputs=[color_group, state_in.particle_q, model.particle_displacements],
                    device=model.device,
                )

            wp.copy(state_out.particle_q, state_in.particle_q)

        # Update velocity
        wp.launch(
            kernel=update_velocity,
            inputs=[dt, model.particle_q_prev, state_out.particle_q, state_out.particle_qd],
            dim=model.particle_count,
            device=model.device,
        )


# ============================================================================
# Section 4: Cylinder mesh generation
# ============================================================================

# Kuhn 6-tet decomposition of a hex cell
_KUHN_TETS = [
    [0, 1, 2, 6], [0, 1, 6, 5], [0, 3, 6, 2],
    [0, 3, 7, 6], [0, 4, 5, 6], [0, 4, 6, 7],
]

def generate_cylinder_mesh_y(length, radius, n_axial=6, n_radial=2, n_circ=8):
    """Generate a tet mesh for a cylinder along Y axis (bottom Y=0, top Y=length).

    Uses radial layers with center node per axial slice.
    """
    nodes = []
    n_per_layer = 1 + n_radial * n_circ

    for iy in range(n_axial + 1):
        y = iy * length / n_axial
        nodes.append([0.0, y, 0.0])  # center node
        for ir in range(1, n_radial + 1):
            r = radius * ir / n_radial
            for ic in range(n_circ):
                theta = 2.0 * np.pi * ic / n_circ
                nodes.append([r * np.cos(theta), y, r * np.sin(theta)])
    nodes = np.array(nodes, dtype=np.float64)

    def idx(iy, ir, ic):
        if ir == 0:
            return iy * n_per_layer
        return iy * n_per_layer + 1 + (ir - 1) * n_circ + (ic % n_circ)

    tets = []

    for iy in range(n_axial):
        # Center to ring1: triangular prisms -> 3 tets each
        for ic in range(n_circ):
            ic_next = (ic + 1) % n_circ
            c0, a0, b0 = idx(iy, 0, 0), idx(iy, 1, ic), idx(iy, 1, ic_next)
            c1, a1, b1 = idx(iy+1, 0, 0), idx(iy+1, 1, ic), idx(iy+1, 1, ic_next)
            tets.append([c0, a0, b0, c1])
            tets.append([a0, b0, c1, a1])
            tets.append([b0, c1, a1, b1])

        # Ring to ring: hex -> 6 tets
        for ir in range(1, n_radial):
            for ic in range(n_circ):
                ic_next = (ic + 1) % n_circ
                v = [
                    idx(iy, ir, ic),        idx(iy, ir+1, ic),
                    idx(iy, ir+1, ic_next),  idx(iy, ir, ic_next),
                    idx(iy+1, ir, ic),       idx(iy+1, ir+1, ic),
                    idx(iy+1, ir+1, ic_next), idx(iy+1, ir, ic_next),
                ]
                for lt in _KUHN_TETS:
                    tets.append([v[lt[0]], v[lt[1]], v[lt[2]], v[lt[3]]])

    tets = np.array(tets, dtype=int)

    # Fix orientation
    valid = []
    for e in range(len(tets)):
        v0, v1, v2, v3 = tets[e]
        Dm = np.column_stack([
            nodes[v1] - nodes[v0],
            nodes[v2] - nodes[v0],
            nodes[v3] - nodes[v0],
        ])
        det = np.linalg.det(Dm)
        if abs(det) < 1e-15:
            continue
        if det < 0:
            tets[e, 1], tets[e, 2] = tets[e, 2], tets[e, 1]
        valid.append(e)
    tets = tets[valid]

    return nodes, tets
