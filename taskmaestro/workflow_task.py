"""Factory for wrapping a Workflow as a single Task."""

from __future__ import annotations

from typing import Any

from taskmaestro.context import ExecutionContext
from taskmaestro.exceptions import WorkflowDefinitionError, WorkflowTaskError
from taskmaestro.job import EmptyConfig, Job, JobConfiguration, JobStatus
from taskmaestro.runner import Runner
from taskmaestro.task import Task, get_input_type
from taskmaestro.workflow import Workflow


def _unsourced_config(workflow: Workflow) -> list[str]:
    """Config fields and map sources that have no config default."""
    missing: list[str] = []
    for name in workflow._tasks:
        required = set(workflow.get_config_fields(name))
        task_map = workflow.get_task_map(name)
        if task_map is not None:
            required.add(task_map.over)
        defaults = workflow.get_config_defaults(name)
        missing.extend(f"{name}.{key}" for key in sorted(required - defaults.keys()))
    return missing


def workflow_task(
    workflow: Workflow,
    *,
    name: str | None = None,
    job_configuration: JobConfiguration | None = None,
) -> type[Task[Any, Any]]:
    """Create a Task subclass that wraps an entire workflow as a single task.

    The generated task's input type is derived from the inner workflow's sole
    unconfigured root task, and its output type from the inner workflow's result
    task. Prefer ``workflow.as_task()`` in application code; this function remains
    available when a factory-style API is more convenient.

    Args:
        workflow: The inner Workflow to wrap.
        name: Optional name override; defaults to workflow.name.
        job_configuration: Optional JobConfiguration for inner tasks with config_fields.

    Returns:
        A new Task subclass that runs the inner workflow with the outer task's
        ``ExecutionContext``. The inner workflow is an opaque lifecycle boundary:
        hooks on the outer runner observe the generated task, not its inner tasks.

    Raises:
        WorkflowDefinitionError: If the inner workflow does not have exactly one
            root task without config_fields (unless all roots are covered by
            job_configuration).

    At run time, a failure inside the inner workflow surfaces as
    :class:`~taskmaestro.exceptions.WorkflowTaskError`, which carries the
    completed inner :class:`~taskmaestro.job.Job` and chains the original
    exception as ``__cause__``.
    """
    # Root tasks consuming the job input (not configured, not mapped).
    roots = [(name, workflow._tasks[name]) for name in workflow.input_root_names()]

    all_roots_configured = False

    if len(roots) == 0:
        if job_configuration is None:
            if not any(workflow.get_config_defaults(name) for name in workflow._tasks):
                raise WorkflowDefinitionError(
                    f"Inner workflow '{workflow.name}' has no root tasks without config_fields; "
                    f"cannot derive input type for workflow_task"
                )
            unsourced = _unsourced_config(workflow)
            if unsourced:
                raise WorkflowDefinitionError(
                    f"Inner workflow '{workflow.name}' needs a job_configuration or "
                    f"config_defaults for: {unsourced}"
                )
        # Every root is configured by job_configuration or config_defaults, so the
        # wrapper is self-contained: use EmptyConfig as input type.
        all_roots_configured = True
        input_type: type[Any] = EmptyConfig
    elif len(roots) > 1:
        root_names = [r[0] for r in roots]
        raise WorkflowDefinitionError(
            f"Inner workflow '{workflow.name}' has multiple root tasks without "
            f"config_fields ({root_names}); workflow_task requires exactly one"
        )
    else:
        input_type = get_input_type(roots[0][1])

    output_type = workflow.get_output_annotation(workflow.result_task_name)

    resolved_name = name if name is not None else workflow.name
    inner_wf = workflow
    inner_jc = job_configuration
    _all_configured = all_roots_configured

    class _WorkflowTask(Task[input_type, output_type]):  # type: ignore[valid-type]
        name = resolved_name
        _inner_workflow = inner_wf
        _inner_job_configuration = inner_jc

        def run(self, input: Any, ctx: ExecutionContext) -> Any:
            cfg = EmptyConfig() if _all_configured else input
            job = Job(workflow=inner_wf, config=cfg, job_configuration=inner_jc)
            result_job = Runner().run(job, ctx=ctx)
            if result_job.status == JobStatus.FAILED:
                raise WorkflowTaskError(inner_wf.name, result_job) from result_job.exception
            return result_job.result

    _WorkflowTask.__name__ = f"WorkflowTask_{resolved_name}"
    _WorkflowTask.__qualname__ = f"WorkflowTask_{resolved_name}"

    return _WorkflowTask
