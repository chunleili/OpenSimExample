import numpy as np

# ============================================================================
# OpenSim comparison model
# ============================================================================

def osim_sliding_ball(muscle_length, ball_mass, sigma0, muscle_radius,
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
