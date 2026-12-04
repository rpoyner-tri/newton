# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Box stack as an ordinary assertion-bearing test that can also run interactively.

Run it with the debug viewer::

    uv run --extra dev -m newton.tests -k test_box_stack_settles --debug-viewer gl
"""

import unittest
from types import SimpleNamespace

import numpy as np
import warp as wp

import newton
from newton._src.viewer.debug_session import DebugRunIncomplete, DebugSession, example_factory, run_workload
from newton._src.viewer.viewer_null import ViewerNull


class BoxStack:
    """Three boxes dropped onto the ground. Same setup, step and check for CI and debugging."""

    def __init__(self, viewer):
        self.viewer = viewer
        self.sim_time = 0.0
        self.frame_dt = 1.0 / 60.0
        self.substeps = 8
        self.sim_dt = self.frame_dt / self.substeps

        builder = newton.ModelBuilder()
        builder.add_ground_plane()
        self.half = 0.25
        for i in range(3):
            body = builder.add_body(xform=wp.transform(p=wp.vec3(0.0, 0.0, 0.4 + 0.6 * i), q=wp.quat_identity()))
            builder.add_shape_box(body, hx=self.half, hy=self.half, hz=self.half)
        self.model = builder.finalize()
        self.solver = newton.solvers.SolverXPBD(self.model, iterations=10)
        self.pipeline = newton.CollisionPipeline(self.model)
        self.contacts = self.pipeline.contacts()
        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()
        self._initial_q = self.state_0.body_q.numpy().copy()

    @property
    def state(self):
        return self.state_0

    def reset(self):
        self.state_0.body_q.assign(self._initial_q)
        self.state_0.body_qd.zero_()
        self.sim_time = 0.0

    def step(self):
        self.pipeline.collide(self.state_0, self.contacts)
        for _ in range(self.substeps):
            self.state_0.clear_forces()
            self.viewer.apply_forces(self.state_0)  # no-op when headless
            self.solver.step(self.state_0, self.state_1, self.control, self.contacts, self.sim_dt)
            self.state_0, self.state_1 = self.state_1, self.state_0
        self.sim_time += self.frame_dt

    def check(self):
        q = self.state_0.body_q.numpy()
        assert np.all(np.isfinite(q)), "non-finite body transforms"
        assert np.all(q[:, 2] > self.half - 0.05), f"a box sank into the ground: z={q[:, 2]}"
        assert np.all(np.abs(q[:, :2]) < 0.2), f"stack toppled: xy={q[:, :2]}"


class TestDebugSession(unittest.TestCase):
    def test_box_stack_settles(self):
        # Interactive when the runner is invoked with --debug-viewer, headless otherwise.
        """Check that box stack settles."""
        run_workload(BoxStack, num_steps=240)

    def test_failed_check_is_raised_headless(self):
        """Check that failed check is raised headless."""

        class Failing(BoxStack):
            def check(self):
                raise AssertionError("expected failure")

        with self.assertRaisesRegex(AssertionError, "expected failure"):
            run_workload(Failing, num_steps=3, debug_viewer="")

    def test_reset_restarts_budget_and_check(self):
        """Check that reset restarts budget and check."""
        calls = {"steps": 0, "checks": 0, "resets": 0}

        class Counter:
            model = None
            state = None

            def step(self):
                calls["steps"] += 1

            def reset(self):
                calls["resets"] += 1
                viewer.set_paused(False)  # the budget pauses an interactive run; resume to re-run it

            def check(self):
                calls["checks"] += 1

        viewer = ViewerNull(num_frames=8)
        session = DebugSession(Counter(), viewer, num_steps=3, interactive=True)
        orig_step = Counter.step

        def step_and_reset(self):
            orig_step(self)
            if calls["steps"] == 3 and calls["resets"] == 0:
                viewer.request_reset()

        Counter.step = step_and_reset
        session.run()
        self.assertEqual(calls["resets"], 1)
        self.assertEqual(calls["checks"], 2)  # once before the reset, once after the budget restarts

    def test_early_viewer_stop_is_not_a_pass(self):
        """Check that early viewer stop is not a pass."""
        checks = []

        class Early:
            model = None
            state = None

            def step(self):
                pass

            def check(self):
                checks.append(True)

        viewer = ViewerNull(num_frames=2)
        with self.assertRaises(DebugRunIncomplete):
            DebugSession(Early(), viewer, num_steps=10, interactive=True).run()
        self.assertEqual(checks, [])

    def test_existing_viewer_model_binding_is_kept(self):
        # A workload may bind the viewer to something other than its own model (e.g. a ModelView).
        # The session must not replace that binding.
        """Check that existing viewer model binding is kept."""

        class Owner(BoxStack):
            def __init__(self, viewer):
                super().__init__(viewer)
                builder = newton.ModelBuilder()
                builder.add_ground_plane()
                self.view_model = builder.finalize()
                viewer.set_model(self.view_model)

        viewer = ViewerNull(num_frames=4)
        owner = Owner(viewer)
        DebugSession(owner, viewer, num_steps=2, interactive=True).run()
        self.assertIs(viewer.model, owner.view_model)

    def test_headless_early_stop_fails_instead_of_skipping(self):
        """Check that headless early stop fails instead of skipping."""

        class Quiet(BoxStack):
            def render(self):  # consumes two frames per call, exhausting the frame budget early
                self.viewer.begin_frame(0.0)
                self.viewer.end_frame()
                self.viewer.begin_frame(0.0)
                self.viewer.end_frame()

        with self.assertRaises(DebugRunIncomplete):
            run_workload(Quiet, num_steps=5, debug_viewer="")

    def test_viewer_closed_on_workload_error(self):
        """Check that viewer closed on workload error."""
        closed = []

        class Boom:
            model = None
            state = None

            def step(self):
                raise RuntimeError("boom")

        viewer = ViewerNull(num_frames=5)
        viewer.close = lambda: closed.append(True)
        with self.assertRaisesRegex(RuntimeError, "boom"):
            DebugSession(Boom(), viewer, num_steps=2, interactive=False).run()
        self.assertEqual(closed, [True])


class TestExampleAsWorkload(unittest.TestCase):
    """An unmodified public example, run through the harness with its own test_final assertions."""

    def test_basic_shapes(self):
        """Check that basic shapes."""
        try:
            from newton.examples.basic.example_basic_shapes import Example  # noqa: PLC0415
        except ImportError as e:
            self.skipTest(f"example dependencies unavailable: {e}")
        run_workload(example_factory(Example), num_steps=150)


class TestViewerGLReopen(unittest.TestCase):
    def test_second_headless_viewer_runs_after_first_closes(self):
        """Check that second headless viewer runs after first closes."""
        try:
            from newton._src.viewer.viewer_gl import ViewerGL  # noqa: PLC0415
        except Exception as e:
            self.skipTest(f"ViewerGL unavailable: {e}")
        for _ in range(2):
            try:
                viewer = ViewerGL(headless=True, num_frames=5)
            except Exception as e:
                self.skipTest(f"ViewerGL cannot be created here: {e}")
            frames = 0
            try:
                while viewer.is_running():
                    viewer.begin_frame(0.0)
                    viewer.end_frame()
                    frames += 1
            finally:
                viewer.close()
            self.assertEqual(frames, 5)


class TestRunnerDebugViewerOption(unittest.TestCase):
    def test_debug_viewer_implies_serial_execution_and_keeps_the_kernel_cache(self):
        """Check that --debug-viewer runs serially, keeps the Warp kernel cache and exports the backend."""
        import os  # noqa: PLC0415
        from unittest import mock  # noqa: PLC0415

        from newton.tests.thirdparty.unittest_parallel import _apply_debug_viewer_options  # noqa: PLC0415

        args = SimpleNamespace(debug_viewer="gl", serial_fallback=False, no_cache_clear=False)
        with mock.patch.dict(os.environ, {}, clear=False):
            _apply_debug_viewer_options(args)
            self.assertEqual(os.environ["NEWTON_DEBUG_VIEWER"], "gl")
        self.assertTrue(args.serial_fallback)
        self.assertTrue(args.no_cache_clear)

    def test_without_debug_viewer_the_options_and_environment_are_left_alone(self):
        """Check that normal runs keep their options and never inherit interactive mode from the shell."""
        import os  # noqa: PLC0415
        from unittest import mock  # noqa: PLC0415

        from newton.tests.thirdparty.unittest_parallel import _apply_debug_viewer_options  # noqa: PLC0415

        args = SimpleNamespace(debug_viewer=None, serial_fallback=False, no_cache_clear=False)
        with mock.patch.dict(os.environ, {"NEWTON_DEBUG_VIEWER": "gl"}):
            _apply_debug_viewer_options(args)
            self.assertNotIn("NEWTON_DEBUG_VIEWER", os.environ)
        self.assertFalse(args.serial_fallback)
        self.assertFalse(args.no_cache_clear)


if __name__ == "__main__":
    unittest.main(verbosity=2)
