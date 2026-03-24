import numpy as np

# ============================================================================
# OpenSim Moco comparison model
# ============================================================================

def osim_sliding_ball(muscle_length, ball_mass, sigma0, muscle_radius,
                      excitation_func, t_end, dt=0.001):
    """Build OpenSim 1-DOF model and run Moco trajectory optimization.

    SliderJoint along Y-axis. Muscle spans from ceiling to ball.
    Uses MocoControlTrackingGoal to follow the prescribed excitation,
    making the result comparable to the VBD forward simulation.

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

    # --- Build model (no PrescribedController — Moco manages controls) ---
    model = osim.Model()
    model.setName("vbd_muscle_comparison")
    model.set_gravity(osim.Vec3(0, -9.81, 0))

    body = osim.Body("ball", ball_mass, osim.Vec3(0), osim.Inertia(0.001))
    model.addBody(body)

    joint = osim.SliderJoint("slider",
                             model.getGround(), osim.Vec3(0), osim.Vec3(0, 0, np.pi/2),
                             body, osim.Vec3(0), osim.Vec3(0, 0, np.pi/2))
    coord = joint.updCoordinate()
    coord.setName("height")
    coord.setDefaultValue(0.0)
    coord.setRangeMin(-1.0)
    coord.setRangeMax(1.0)
    coord.set_clamped(False)
    model.addJoint(joint)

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

    body.attachGeometry(osim.Sphere(0.05))

    model.finalizeConnections()
    model.printToXML("vbd_muscle_comparison.osim")
    print("Wrote vbd_muscle_comparison.osim")

    # --- Moco Study ---
    study = osim.MocoStudy()
    study.setName("vbd_muscle_moco")

    problem = study.updProblem()
    problem.setModelAsCopy(model)

    problem.setTimeBounds(
        osim.MocoInitialBounds(0.0),
        osim.MocoFinalBounds(t_end),
    )

    # State bounds
    problem.setStateInfo("/jointset/slider/height/value",
                         osim.MocoBounds(-1.0, 1.0),
                         osim.MocoInitialBounds(0.0))
    problem.setStateInfo("/jointset/slider/height/speed",
                         osim.MocoBounds(-50, 50),
                         osim.MocoInitialBounds(0.0))
    problem.setStateInfo("/forceset/muscle/activation",
                         osim.MocoBounds(0.0, 1.0),
                         osim.MocoInitialBounds(0.01))

    # Control bounds
    problem.setControlInfo("/forceset/muscle", osim.MocoBounds(0.0, 1.0))

    # Track prescribed excitation via MocoControlTrackingGoal
    exc_table = osim.TimeSeriesTable()
    labels = osim.StdVectorString()
    labels.append("/forceset/muscle")
    exc_table.setColumnLabels(labels)
    for t in np.arange(0, t_end + dt / 2, dt):
        exc_table.appendRow(float(t), osim.RowVector(1, float(excitation_func(t))))

    tracking = osim.MocoControlTrackingGoal("excitation_tracking")
    tracking.setReference(osim.TableProcessor(exc_table))
    tracking.setWeight(1000.0)
    problem.addGoal(tracking)

    # Solver
    solver = study.initCasADiSolver()
    n_mesh = min(int(t_end / dt), 100)
    solver.set_num_mesh_intervals(n_mesh)

    print(f"Moco model: F_max={max_isometric_force:.1f}N, "
          f"L_opt={muscle_length:.3f}m, ball={ball_mass}kg")
    print(f"Solving Moco ({n_mesh} mesh intervals)...")

    solution = study.solve()
    solution.write("vbd_muscle_comparison_solution.sto")
    print("Wrote vbd_muscle_comparison_solution.sto")

    # --- Extract results ---
    state = model.initSystem()
    states_table = solution.exportToStatesTable()
    col_labels = list(states_table.getColumnLabels())
    n_rows = states_table.getNumRows()

    msl = osim.DeGrooteFregly2016Muscle.safeDownCast(
        model.getForceSet().get("muscle"))

    times, positions, forces = [], [], []
    norm_fiber_lengths, active_forces, passive_forces = [], [], []

    for i in range(n_rows):
        t = states_table.getIndependentColumn()[i]
        row = states_table.getRowAtIndex(i)

        state.setTime(t)
        for j, name in enumerate(col_labels):
            model.setStateVariableValue(state, name, row[j])

        model.realizeDynamics(state)

        ball_y = model.getCoordinateSet().get("height").getValue(state)
        force = abs(msl.getActuation(state))
        nfl = msl.getNormalizedFiberLength(state)
        af = msl.getActiveFiberForce(state)
        pf = msl.getPassiveFiberForce(state)

        times.append(t)
        positions.append(ball_y)
        forces.append(force)
        norm_fiber_lengths.append(nfl)
        active_forces.append(af)
        passive_forces.append(pf)

        if (i + 1) % 50 == 0:
            print(f"  Extract {i+1}/{n_rows}: t={t:.4f}, "
                  f"y={ball_y:.4f}, nfl={nfl:.4f}, F={force:.1f}")

    print(f"Moco: {len(times)} time points extracted.")

    return {
        'times': np.array(times),
        'positions': np.array(positions),
        'forces': np.array(forces),
        'norm_fiber_lengths': np.array(norm_fiber_lengths),
        'active_forces': np.array(active_forces),
        'passive_forces': np.array(passive_forces),
        'max_iso_force': max_isometric_force,
    }
