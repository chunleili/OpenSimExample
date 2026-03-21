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
import os
import time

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
# NumPy helper functions for DGF curves (for plotting)
# ============================================================================

def _gaussian_like_np(x, b1, b2, b3, b4):
    return b1 * np.exp(-0.5 * (x - b2) ** 2 / (b3 + b4 * x) ** 2)

def _afl_np(l_norm):
    """Active force-length multiplier."""
    return (_gaussian_like_np(l_norm, b11, b21, b31, b41)
            + _gaussian_like_np(l_norm, b12, b22, b32, b42)
            + _gaussian_like_np(l_norm, b13, b23, b33, b43))

def _pfl_np(l_norm, e0=0.6, min_nl=0.2):
    """Passive force-length multiplier."""
    l_norm = np.asarray(l_norm, dtype=float)
    offset = np.exp(KPE * (min_nl - 1.0) / e0)
    denom = np.exp(KPE) - offset
    exponent = np.clip(KPE * (l_norm - 1.0) / e0, -50.0, 50.0)
    return (np.exp(exponent) - offset) / denom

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
        f_total = sigma0 * (activation * fL + fPE)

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
        else:
            m.tet_indices = None
            m.tet_poses = None
            m.tet_materials = None
            m.tet_fiber_dirs = None
            m.tet_sigma0 = None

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
# Graph coloring (simple greedy)
# ============================================================================

def build_greedy_coloring(model, tet_indices_list):
    """Simple greedy graph coloring for Gauss-Seidel parallel VBD."""
    n = model.particle_count
    # Build adjacency graph (vertex-vertex through shared tets)
    neighbors = [set() for _ in range(n)]
    for tet in tet_indices_list:
        verts = [int(v) for v in tet]
        for a in verts:
            for b in verts:
                if a != b:
                    neighbors[a].add(b)

    colors = [-1] * n
    num_colors = 0
    for v in range(n):
        used = set()
        for nb in neighbors[v]:
            if colors[nb] >= 0:
                used.add(colors[nb])
        c = 0
        while c in used:
            c += 1
        colors[v] = c
        if c >= num_colors:
            num_colors = c + 1

    # Group vertices by color
    groups = [[] for _ in range(num_colors)]
    for v in range(n):
        groups[colors[v]].append(v)

    model.particle_color_groups = [
        wp.array(g, dtype=wp.int32, device=model.device) for g in groups if len(g) > 0
    ]
    print(f"Greedy coloring: {n} vertices -> {len(model.particle_color_groups)} colors")


# ============================================================================
# SolverVBD
# ============================================================================

class SolverVBD:
    def __init__(self, model: Model, iterations: int = 20):
        self.model = model
        self.iterations = iterations

    def step(self, state_in: State, state_out: State, dt: float, activation: float = 0.0):
        model = self.model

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


# ============================================================================
# Activation dynamics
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
# OpenSim comparison model
# ============================================================================

def build_and_run_opensim(muscle_length, ball_mass, sigma0, muscle_radius,
                          excitation_func, t_end, dt=0.001):
    """Build OpenSim 1-DOF model and run forward simulation.

    SliderJoint along Y-axis (default axis). Coordinate = displacement of ball
    from its initial position (which is at the origin, muscle_length below ceiling).
    Muscle spans from ceiling (0, muscle_length, 0) down to ball body frame.

    Returns dict with 'times', 'positions', 'forces', 'norm_fiber_lengths',
    'active_forces', 'passive_forces', or None if opensim unavailable.
    """
    try:
        import opensim as osim
    except ImportError:
        print("OpenSim not available — skipping comparison.")
        return None

    # Match VBD: max_isometric_force = sigma0 * PCSA
    pcsa = np.pi * muscle_radius ** 2
    max_isometric_force = sigma0 * pcsa

    # --- Build model ---
    model = osim.Model()
    model.setName("vbd_muscle_comparison")
    model.set_gravity(osim.Vec3(0, -9.81, 0))

    # Body = iron ball at origin
    body = osim.Body("ball", ball_mass, osim.Vec3(0), osim.Inertia(0.001))
    model.addBody(body)

    # SliderJoint: default axis is X in parent. We want Y motion.
    # Simple approach: ground -> slider -> body.
    # The slider coordinate moves the body along its default axis.
    # We orient the joint so its axis aligns with Y.
    joint = osim.SliderJoint("slider",
                             model.getGround(), osim.Vec3(0), osim.Vec3(0, 0, np.pi/2),
                             body, osim.Vec3(0), osim.Vec3(0, 0, np.pi/2))
    coord = joint.updCoordinate()
    coord.setName("height")
    coord.setDefaultValue(0.0)  # ball starts at ground origin
    coord.setRangeMin(-1.0)
    coord.setRangeMax(1.0)
    coord.set_clamped(False)
    model.addJoint(joint)

    # Muscle: origin at ceiling, insertion on ball
    muscle = osim.DeGrooteFregly2016Muscle()
    muscle.setName("muscle")
    muscle.set_max_isometric_force(max_isometric_force)
    muscle.set_optimal_fiber_length(muscle_length)
    muscle.set_tendon_slack_length(0.001)
    muscle.set_pennation_angle_at_optimal(0.0)
    muscle.set_fiber_damping(0.01)
    muscle.set_max_contraction_velocity(10.0)
    muscle.set_ignore_tendon_compliance(True)
    muscle.set_ignore_activation_dynamics(False)
    muscle.addNewPathPoint("origin", model.updGround(),
                           osim.Vec3(0, muscle_length, 0))
    muscle.addNewPathPoint("insertion", body, osim.Vec3(0, 0, 0))
    model.addForce(muscle)

    # Prescribed excitation
    controller = osim.PrescribedController()
    controller.addActuator(muscle)
    pwl = osim.PiecewiseLinearFunction()
    n_pts = int(t_end / dt) + 2
    for i in range(n_pts):
        t = i * dt
        pwl.addPoint(t, float(excitation_func(t)))
    controller.prescribeControlForActuator("muscle", pwl)
    model.addController(controller)

    model.finalizeConnections()
    state = model.initSystem()

    print(f"OpenSim model: F_max={max_isometric_force:.1f}N, "
          f"L_opt={muscle_length:.3f}m, ball={ball_mass}kg")

    # --- Forward simulation ---
    manager = osim.Manager(model)
    manager.setIntegratorAccuracy(1e-5)
    manager.initialize(state)

    times, positions, forces = [], [], []
    norm_fiber_lengths, active_forces, passive_forces = [], [], []
    n_steps = int(t_end / dt)
    print(f"Running OpenSim forward: {n_steps} steps...")

    msl = osim.DeGrooteFregly2016Muscle.safeDownCast(
        model.getForceSet().get("muscle"))

    for step in range(n_steps):
        t_target = (step + 1) * dt
        try:
            state = manager.integrate(t_target)
        except Exception as e:
            print(f"  OpenSim error at t={t_target:.4f}: {e}")
            break

        model.realizeDynamics(state)
        coord_val = model.getCoordinateSet().get("height").getValue(state)
        ball_y = coord_val

        force = abs(msl.getActuation(state))
        nfl = msl.getNormalizedFiberLength(state)
        af = msl.getActiveFiberForce(state)
        pf = msl.getPassiveFiberForce(state)

        times.append(state.getTime())
        positions.append(ball_y)
        forces.append(force)
        norm_fiber_lengths.append(nfl)
        active_forces.append(af)
        passive_forces.append(pf)

        if (step + 1) % 100 == 0:
            print(f"  step {step+1}/{n_steps}: t={state.getTime():.4f}, "
                  f"y={ball_y:.4f}, nfl={nfl:.4f}, F={force:.1f}")

    return {
        'times': np.array(times),
        'positions': np.array(positions),
        'forces': np.array(forces),
        'norm_fiber_lengths': np.array(norm_fiber_lengths),
        'active_forces': np.array(active_forces),
        'passive_forces': np.array(passive_forces),
        'max_iso_force': max_isometric_force,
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
        # Normalize OpenSim forces to max_iso_force to get normalized force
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


# ============================================================================
# Demo
# ============================================================================

def run_demo(device="cuda:0"):
    """Run VBD muscle demo with OpenSim comparison."""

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
    build_greedy_coloring(model, builder.tet_indices)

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
        osim_data = build_and_run_opensim(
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
