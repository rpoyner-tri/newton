# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Tests for the ``SOLVER_ITERATIONS`` observable of :class:`~newton.solvers.SolverMuJoCo`."""

import unittest

import numpy as np

import newton
from newton.solvers import SolverMuJoCo
from newton.tests.solver_mujoco.test_mujoco_solver_residual import _box_stack_builder, _build_model

ITERATIONS = SolverMuJoCo.ObservableKind.SOLVER_ITERATIONS
DT = 1.0 / 60.0


def _step(solver, model, observables, steps):
    state_in, state_out, control = model.state(), model.state(), model.control()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_in)
    for _ in range(steps):
        solver.step(state_in, state_out, control, None, DT, observables=observables)
        state_in, state_out = state_out, state_in


class TestSolverIterations(unittest.TestCase):
    def test_reports_the_per_world_count_on_the_gpu_backend(self):
        """Check that the observable equals MuJoCo Warp's own per-world iteration counts."""
        model = _build_model(world_count=3)
        solver = SolverMuJoCo(model, iterations=20, ls_iterations=50)
        observables = solver.observables({ITERATIONS})
        _step(solver, model, observables, steps=15)
        values = observables.solver_iterations.numpy()
        self.assertEqual(values.shape, (model.world_count + 1,))
        np.testing.assert_array_equal(values[: model.world_count], solver.mjw_data.solver_niter.numpy())
        self.assertEqual(values[-1], 0)
        self.assertTrue(np.all(values[: model.world_count] <= 20))
        self.assertGreater(values[: model.world_count].max(), 0)

    def test_the_iteration_limit_is_reported_when_the_solve_is_cut_short(self):
        """Check that a one-iteration budget reports one iteration."""
        model = _build_model(world_count=2)
        solver = SolverMuJoCo(model, iterations=1, ls_iterations=50)
        observables = solver.observables({ITERATIONS})
        _step(solver, model, observables, steps=15)
        self.assertLessEqual(observables.solver_iterations.numpy().max(), 1)

    def test_a_model_without_worlds_reports_in_the_global_entry(self):
        """Check that a model built without begin_world reports in the final entry."""
        builder = _box_stack_builder()
        builder.add_ground_plane()
        model = builder.finalize()
        solver = SolverMuJoCo(model, iterations=20, ls_iterations=50)
        observables = solver.observables({ITERATIONS})
        _step(solver, model, observables, steps=15)
        values = observables.solver_iterations.numpy()
        self.assertEqual(values[0], 0)
        self.assertEqual(values[-1], solver.mjw_data.solver_niter.numpy()[0])

    def test_cpu_backend_matches_mujoco(self):
        """Check that the C backend reports ``mj_data.solver_niter``."""
        model = _build_model(world_count=1)
        solver = SolverMuJoCo(model, use_mujoco_cpu=True, iterations=20)
        observables = solver.observables({ITERATIONS})
        _step(solver, model, observables, steps=15)
        values = observables.solver_iterations.numpy()
        self.assertEqual(values[0], int(solver.mj_data.solver_niter[0]))
        self.assertGreater(values[0], 0)

    def test_graph_capture(self):
        """Check that the copy is captured and replayed with the step."""
        import warp as wp  # noqa: PLC0415

        if not wp.get_device().is_cuda:
            self.skipTest("CUDA graph capture needs a CUDA device")
        model = _build_model(world_count=2)
        solver = SolverMuJoCo(model, iterations=20, ls_iterations=50)
        observables = solver.observables({ITERATIONS})
        state_in, state_out, control = model.state(), model.state(), model.control()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state_in)
        solver.step(state_in, state_out, control, None, DT, observables=observables)  # warm up
        with wp.ScopedCapture() as capture:
            solver.step(state_in, state_out, control, None, DT, observables=observables)
        observables.solver_iterations.zero_()
        wp.capture_launch(capture.graph)
        values = observables.solver_iterations.numpy()
        np.testing.assert_array_equal(values[: model.world_count], solver.mjw_data.solver_niter.numpy())


if __name__ == "__main__":
    unittest.main()
