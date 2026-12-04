# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Developer scenario: a box pyramid settling under MuJoCo Warp, with the solver residual.

PROTOTYPE for the developer-scenario surface discussed in issues #2378 and #3510. It is an ordinary
assertion-bearing test, so CI runs it headless like any other test, and it can be run interactively
through the shared debug harness without a second simulation path::

    uv run --extra dev -m newton.tests -k scenario_pyramid_settling --debug-viewer gl

Interactively, the ViewerGL workspace shows the logged solver observables (the MuJoCo residual and the overflow
bitmask) in its Solver tab, its inspectors list the model, state and control (select a box in the viewport), and
right-click dragging pushes boxes. After the step budget the run pauses and, if a check failed, keeps the failing
state on screen.

Scenario metadata (a proposed convention, not an enforced mechanism):

- **Purpose:** watch how MuJoCo Warp's constraint solver behaves under a dense stack of contacts: whether it
  settles, how far the stack sags, and what the solver residual looks like while it does.
- **Owner:** unassigned.
- **Status:** experimental; thresholds are set from measurements on one GPU and may need tuning.
- **CI cadence:** every pull request (about two seconds of simulation after kernel compilation).
- **Dependencies:** ``mujoco`` and ``mujoco_warp``; a viewer only for interactive runs.

Acceptance criteria:

- ``PYR-1``: the simulation stays finite and the solver reports no capacity overflow.
- ``PYR-2``: the pyramid is at rest at the end: no box moves faster than ``MAX_SETTLED_SPEED``.
- ``PYR-3``: contact compliance is bounded: no box sags more than ``MAX_SAG`` from where it started.
- ``PYR-4``: the pyramid stays in place: no box drifts sideways more than ``MAX_DRIFT``.
- ``PYR-5``: the solver converges: the MuJoCo residual of the last step is below ``MAX_RESIDUAL``.
"""

import unittest

import numpy as np
import warp as wp

import newton
from newton._src.viewer.debug_session import run_workload
from newton.tests.unittest_utils import MUJOCO_MODULES, requires

ROWS = 6
HALF = 0.4
SPACING = 2.0 * HALF * 1.02
FRAME_DT = 1.0 / 100.0
STEPS = 300

# Measured on one GPU with a safety factor of at least two; see the scenario metadata above.
MAX_SETTLED_SPEED = 0.05  # [m/s] measured about 0.007
MAX_SAG = 0.02  # [m] measured about 0.006
MAX_DRIFT = 0.005  # [m] measured about 0.0005
MAX_RESIDUAL = 1.0e-2  # scaled, dimensionless; measured at most 9e-4 over the last 100 steps


class PyramidSettling:
    """A pyramid of boxes dropped onto the ground. The same setup, step and checks serve CI and debugging."""

    def __init__(self, viewer):
        self.viewer = viewer
        self.sim_time = 0.0

        builder = newton.ModelBuilder()
        builder.add_ground_plane()
        builder.begin_world()
        for row in range(ROWS):
            for i in range(ROWS - row):
                x = (i - (ROWS - row - 1) / 2) * SPACING
                z = HALF + row * 2 * HALF * 1.001
                body = builder.add_body(xform=wp.transform(p=wp.vec3(x, 0.0, z), q=wp.quat_identity()))
                builder.add_shape_box(body, hx=HALF, hy=HALF, hz=HALF)
        builder.end_world()
        self.model = builder.finalize()
        viewer.set_model(self.model)

        self.solver = newton.solvers.SolverMuJoCo(self.model, iterations=100, ls_iterations=50, njmax=2000, nconmax=800)
        self.solver.mjw_model.opt.warn_overflow = 0  # capacity overflow is checked through the observable instead
        self.observables = self.solver.observables({"solver_residual", "overflow"})
        viewer.set_solver(self.solver)

        self.control = self.model.control()
        self.contacts = None  # MuJoCo runs its own collision detection
        self.state_0, self.state_1 = self.model.state(), self.model.state()
        self._initial_q = None
        self.reset()

    @property
    def state(self):
        return self.state_0

    def reset(self):
        self.state_0, self.state_1 = self.model.state(), self.model.state()
        newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.state_0)
        self.solver.reset(self.state_0)
        if self._initial_q is None:
            self._initial_q = self.state_0.body_q.numpy().copy()
        self.sim_time = 0.0

    def step(self):
        self.state_0.clear_forces()
        self.viewer.apply_forces(self.state_0)  # right-click dragging; a no-op when headless
        self.solver.step(
            self.state_0, self.state_1, self.control, self.contacts, FRAME_DT, observables=self.observables
        )
        self.state_0, self.state_1 = self.state_1, self.state_0
        self.viewer.log_observables(self.observables)  # shown in the viewer's Solver tab; cheap when headless
        self.sim_time += FRAME_DT

    def check(self):
        q = self.state_0.body_q.numpy()
        qd = self.state_0.body_qd.numpy()
        assert np.all(np.isfinite(q)) and np.all(np.isfinite(qd)), "PYR-1: non-finite body state"
        overflow = int(self.observables.overflow.numpy().max())
        assert overflow == 0, f"PYR-1: the solver reported capacity overflow (bits {overflow:#x})"

        speed = float(np.abs(qd).max())
        assert speed < MAX_SETTLED_SPEED, (
            f"PYR-2: pyramid not at rest, fastest component {speed:.4f} (limit {MAX_SETTLED_SPEED})"
        )

        sag = float((self._initial_q[:, 2] - q[:, 2]).max())
        assert sag < MAX_SAG, f"PYR-3: a box sagged {sag:.4f} m (limit {MAX_SAG})"

        drift = float(np.abs(q[:, :2] - self._initial_q[:, :2]).max())
        assert drift < MAX_DRIFT, f"PYR-4: a box drifted {drift:.4f} m sideways (limit {MAX_DRIFT})"

        residual = float(self.observables.solver_residual.numpy().max())
        assert residual < MAX_RESIDUAL, f"PYR-5: solver residual {residual:.3e} (limit {MAX_RESIDUAL})"


@requires(*MUJOCO_MODULES)
class TestPyramidSettlingScenario(unittest.TestCase):
    def test_pyramid_settles(self):
        """Run the scenario's budget headless, or interactively with --debug-viewer, and check it settled."""
        run_workload(PyramidSettling, STEPS)

    def test_reset_restores_the_initial_pyramid(self):
        """Check that reset puts every box back where it started."""
        from newton._src.viewer.viewer_null import ViewerNull  # noqa: PLC0415

        workload = PyramidSettling(ViewerNull(num_frames=1))
        initial = workload.state.body_q.numpy().copy()
        for _ in range(20):
            workload.step()
        self.assertGreater(float(np.abs(workload.state.body_q.numpy() - initial).max()), 1.0e-4)
        workload.reset()
        np.testing.assert_allclose(workload.state.body_q.numpy(), initial, atol=1.0e-6)

    def test_each_criterion_can_fail(self):
        """Check that the settling checks reject a disturbed pyramid instead of passing vacuously."""
        from newton._src.viewer.viewer_null import ViewerNull  # noqa: PLC0415

        workload = PyramidSettling(ViewerNull(num_frames=1))
        for _ in range(STEPS):
            workload.step()
        workload.check()  # the undisturbed pyramid passes

        def disturbed(edit):
            q = workload.state.body_q.numpy().copy()
            qd = workload.state.body_qd.numpy().copy()
            edit(q, qd)
            workload.state.body_q.assign(q)
            workload.state.body_qd.assign(qd)
            try:
                with self.assertRaises(AssertionError) as raised:
                    workload.check()
                return str(raised.exception)
            finally:
                workload.state.body_q.assign(clean_q)
                workload.state.body_qd.assign(clean_qd)

        clean_q, clean_qd = workload.state.body_q.numpy().copy(), workload.state.body_qd.numpy().copy()
        self.assertIn("PYR-1", disturbed(lambda q, qd: q.__setitem__((0, 0), np.nan)))
        self.assertIn("PYR-2", disturbed(lambda q, qd: qd.__setitem__((3, 0), 1.0)))
        self.assertIn("PYR-3", disturbed(lambda q, qd: q.__setitem__((0, 2), q[0, 2] - 0.1)))
        self.assertIn("PYR-4", disturbed(lambda q, qd: q.__setitem__((5, 0), q[5, 0] + 0.05)))

        residual, overflow = workload.observables.solver_residual, workload.observables.overflow
        residual.fill_(1.0)  # a solve that did not converge
        with self.assertRaisesRegex(AssertionError, "PYR-5"):
            workload.check()
        residual.zero_()
        overflow.fill_(1)  # a capacity overflow reported by the solver
        with self.assertRaisesRegex(AssertionError, "PYR-1"):
            workload.check()


if __name__ == "__main__":
    unittest.main(verbosity=2)
