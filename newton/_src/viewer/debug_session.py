# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Shared run loop for headless CI runs and interactive debug viewing.

PROTOTYPE: module location and names are provisional (see issue #3510).

A *workload* is any object that provides the simulation handles and lifecycle
hooks listed in :class:`DebugWorkload`. :func:`run_workload` drives it with the
same stepping and assertion path whether it runs headless (a
:class:`~newton.viewer.ViewerNull` and a finite step budget, as in CI) or
interactively (a real viewer selected via ``NEWTON_DEBUG_VIEWER`` / the test
runner's ``--debug-viewer`` option).
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    import newton

    from .viewer import ViewerBase

logger = logging.getLogger(__name__)

DEBUG_VIEWER_ENV = "NEWTON_DEBUG_VIEWER"
"""Environment variable naming the interactive viewer backend (e.g. ``"gl"``). Unset or empty disables debugging."""


@runtime_checkable
class DebugWorkload(Protocol):
    """Handles and hooks a workload provides to :func:`run_workload`.

    Required: ``model``, ``state`` and :meth:`step`. Optional (looked up with
    ``getattr``): ``contacts``, ``sim_time``, :meth:`reset`, :meth:`check`
    and :meth:`render`.
    """

    model: newton.Model

    @property
    def state(self) -> newton.State:
        """The current state. Evaluated every frame, so double-buffer swaps are fine."""
        ...

    def step(self) -> None:
        """Advance the simulation by one step."""
        ...


def debug_viewer_kind() -> str | None:
    """Return the requested interactive viewer backend, or None when debugging is disabled."""
    kind = os.environ.get(DEBUG_VIEWER_ENV, "").strip().lower()
    return kind or None


def create_debug_viewer(kind: str) -> ViewerBase:
    """Create the interactive viewer for ``kind``.

    Raises:
        RuntimeError: If the backend is unknown or cannot be created.
    """
    if kind == "gl":
        try:
            from .viewer_gl import ViewerGL  # noqa: PLC0415

            return ViewerGL()
        except Exception as e:
            raise RuntimeError(f"Debug viewer 'gl' is unavailable: {e}") from e
    raise RuntimeError(f"Unknown debug viewer '{kind}'. Supported: gl")


class DebugRunIncomplete(RuntimeError):
    """The viewer stopped before the workload's step budget was reached, so its assertions never ran."""


class DebugSession:
    """Owns the viewer lifecycle and run loop for one workload.

    Args:
        workload: The workload to drive.
        viewer: Viewer used for display and interaction.
        num_steps: Step budget after which :meth:`DebugWorkload.check` runs.
        interactive: Keep running after the budget (paused) and after a failed
            check so the failure can be inspected. Non-interactive runs stop
            at the budget.
    """

    def __init__(
        self,
        workload: Any,
        viewer: ViewerBase,
        *,
        num_steps: int,
        interactive: bool,
    ):
        self.workload = workload
        self.viewer = viewer
        self.num_steps = num_steps
        self.interactive = interactive
        self.steps = 0
        self.checked = False
        self.failure: BaseException | None = None
        self._reset_pending = False

    def _request_reset(self) -> None:
        # Deferred to the loop so a reset never lands in the middle of a step.
        self._reset_pending = True

    def _render(self) -> None:
        w = self.workload
        render = getattr(w, "render", None)
        if callable(render):
            render()
            return
        viewer = self.viewer
        state = w.state
        viewer.begin_frame(float(getattr(w, "sim_time", self.steps)))
        viewer.log_state(state)
        contacts = getattr(w, "contacts", None)
        if contacts is not None:
            viewer.log_contacts(contacts, state)
        viewer.end_frame()

    def _run_check(self) -> None:
        self.checked = True
        check = getattr(self.workload, "check", None)
        if not callable(check):
            return
        try:
            check()
        except Exception as e:
            self.failure = e
            if self.interactive:
                logger.error("Debug session: workload check failed (run paused)", exc_info=True)
                self.viewer.set_paused(True)

    def run(self) -> None:
        """Run until the viewer stops, then close it. Re-raises a failed check afterwards."""
        viewer = self.viewer
        w = self.workload
        try:
            # Examples call viewer.set_model() themselves, possibly with a ModelView. Binding again
            # would replace that view and rebuild viewer state (e.g. picking buffers) that a captured
            # CUDA graph still references, so only bind when the viewer has no model yet.
            model = getattr(w, "model", None)
            if model is not None and getattr(viewer, "model", model) is None:
                viewer.set_model(model)
            if callable(getattr(w, "reset", None)):
                viewer.set_reset_callback(self._request_reset)

            while viewer.is_running():
                if self._reset_pending:
                    self._reset_pending = False
                    w.reset()
                    self.steps = 0
                    self.checked = False
                    self.failure = None

                if viewer.should_step():
                    w.step()
                    self.steps += 1
                self._render()

                if self.steps >= self.num_steps and not self.checked:
                    self._run_check()
                    if self.interactive:
                        viewer.set_paused(True)
                    else:
                        break
        finally:
            viewer.close()
        if self.failure is not None:
            raise self.failure
        if not self.checked:
            raise DebugRunIncomplete(
                f"viewer stopped after {self.steps} of {self.num_steps} steps; workload assertions did not run"
            )


class ExampleWorkload:
    """Adapts a ``newton.examples`` ``Example`` instance to :class:`DebugWorkload`.

    Maps ``state_0`` to ``state``, ``test_final`` to ``check``, and runs
    ``test_post_step`` after every step, so an example's own test-mode
    assertions apply unchanged in debug sessions. Examples have no reset hook
    (the example browser rebuilds them), so no Reset button is offered.
    """

    def __init__(self, example: Any):
        self.example = example
        self.model = getattr(example, "model", None)

    @property
    def state(self):
        return self.example.state_0

    @property
    def contacts(self):
        return getattr(self.example, "contacts", None)

    @property
    def sim_time(self):
        return getattr(self.example, "sim_time", 0.0)

    def step(self) -> None:
        self.example.step()
        post_step = getattr(self.example, "test_post_step", None)
        if callable(post_step):
            post_step()

    def render(self) -> None:
        self.example.render()

    def check(self) -> None:
        self.example.test_final()


def example_factory(example_class: type, args: Any = None) -> Callable[[ViewerBase], ExampleWorkload]:
    """Return a :func:`run_workload` factory for an ``Example`` class.

    Args:
        example_class: A ``newton.examples`` ``Example`` class taking ``(viewer, args)``.
        args: Example arguments; defaults to the shared parser defaults.
    """

    def factory(viewer: ViewerBase) -> ExampleWorkload:
        import newton.examples  # noqa: PLC0415

        example_args = args
        if example_args is None:
            parser = getattr(example_class, "create_parser", newton.examples.create_parser)()
            example_args = newton.examples.default_args(parser)
            # Debug runs carry the example's assertions, so use its test configuration.
            example_args.test = True
        example = example_class(viewer, example_args)
        if callable(getattr(example, "gui", None)) and hasattr(viewer, "register_ui_callback"):
            viewer.register_ui_callback(lambda ui, ex=example: ex.gui(ui), position="side")
        return ExampleWorkload(example)

    return factory


def run_workload(
    factory: Callable[[ViewerBase], Any],
    num_steps: int,
    *,
    debug_viewer: str | None = None,
) -> Any:
    """Create a workload and run it headless, or interactively when debugging is enabled.

    ``factory`` receives the viewer and builds the workload, exactly like an
    example's ``__init__``. Workloads call ``viewer.apply_forces(state)`` in
    their step so picking works interactively; with the headless viewer that
    call is a no-op.

    Args:
        factory: Builds the workload from a viewer.
        num_steps: Step budget after which ``check()`` runs.
        debug_viewer: Backend name; defaults to ``NEWTON_DEBUG_VIEWER``.

    Returns:
        The workload, after the run.
    """
    kind = debug_viewer if debug_viewer is not None else debug_viewer_kind()
    if kind:
        viewer = create_debug_viewer(kind)
        interactive = True
    else:
        from .viewer_null import ViewerNull  # noqa: PLC0415

        # One extra frame so the loop observes the step budget before stopping.
        viewer = ViewerNull(num_frames=num_steps + 1)
        interactive = False
    try:
        workload = factory(viewer)
    except BaseException:
        viewer.close()
        raise
    try:
        DebugSession(workload, viewer, num_steps=num_steps, interactive=interactive).run()
    except DebugRunIncomplete as e:
        if not interactive:
            raise  # a headless run that ends early is a real failure
        import unittest  # noqa: PLC0415

        # Never report success for a run whose assertions did not execute.
        raise unittest.SkipTest(str(e)) from e
    return workload
