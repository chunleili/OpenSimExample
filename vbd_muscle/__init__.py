"""VBD-based volumetric muscle simulation with Hill-type model calibration."""

from .vbd_muscle import (
    active_force_length,
    active_force_length_deriv,
    passive_force_length,
    passive_force_length_deriv,
    force_velocity,
    force_velocity_inverse,
    activation_dynamics,
)
