"""Factory for wrapping a Workflow as a single Task."""

from __future__ import annotations

from typing import Any

from taskmaestro.context import ExecutionContext
from taskmaestro.exceptions import WorkflowDefinitionError, WorkflowTaskError
from taskmaestro.job import EmptyConfig, Job, JobConfiguration, JobStatus
from taskmaestro.runner import Runner
from taskmaestro.task import Task, get_input_type
from taskmaestro.workflow import Workflow, WorkflowInputs, accepted_input_types, root_input


def _with_config_inputs(
    job_configuration: JobConfiguration | None,
    inputs: WorkflowInputs,
    values: Any,
    input_type: type[Any],
) -> JobConfiguration:
    """Add the config values the wrapper got as inputs to the inner configuration.

    Inputs that were not given keep the value of the inner workflow.
    """
    config: dict[str, dict[str, Any]] = {}
    if job_configuration is not None:
        for task_name in job_configuration.configured_tasks():
            config[task_name] = job_configuration.get_config_for_task(task_name)
    for name, (task_name, field_name) in inputs.config_inputs.items():
        # Otherwise ``values`` is only the input of the root (``accepted_input_types``)
        if isinstance(values, input_type) and name in values.model_fields_set:
            config.setdefault(task_name, {})[field_name] = getattr(values, name)
    return JobConfiguration(config)


def _root_input(workflow: Workflow, inputs: WorkflowInputs, values: Any) -> Any:
    """The input of the unconfigured root (if any), without the config inputs."""
    if not inputs.legacy_roots:
        return EmptyConfig()
    root_type = get_input_type(workflow._tasks[inputs.legacy_roots[0]])
    if isinstance(values, accepted_input_types(root_type)):
        return values
    return root_input(values, root_type)


def workflow_task(
    workflow: Workflow,
    *,
    name: str | None = None,
    display_name: str | None = None,
    job_configuration: JobConfiguration | None = None,
) -> type[Task[Any, Any]]:
    """Create a Task subclass that wraps an entire workflow as a single task.

    The generated task's input type is the inner workflow's input (see
    :meth:`Workflow.workflow_inputs`): the input type of an unconfigured root
    task, merged by name with every required object input (an ``ObjectModel``)
    of an inner task that is neither connected nor given a value, and every
    config field and map source, with its value in the inner workflow as the
    default. Its output type is the inner workflow's result task's output. Prefer
    ``workflow.as_task()`` in application code; this function remains available
    when a factory-style API is more convenient.

    Args:
        workflow: The inner Workflow to wrap.
        name: Optional name override; defaults to workflow.name.
        display_name: Optional display name override; defaults to
            workflow.display_name.
        job_configuration: Optional JobConfiguration for inner tasks with config_fields.

    Returns:
        A new Task subclass that runs the inner workflow with the outer task's
        ``ExecutionContext``. The inner workflow is an opaque lifecycle boundary:
        hooks on the outer runner observe the generated task, not its inner tasks.

    Raises:
        WorkflowDefinitionError: If the inner workflow has more than one root
            task without config_fields, or if two inner inputs with the same
            name have different types.

    At run time, a failure inside the inner workflow surfaces as
    :class:`~taskmaestro.exceptions.WorkflowTaskError`, which carries the
    completed inner :class:`~taskmaestro.job.Job` and chains the original
    exception as ``__cause__``.
    """
    # Config defaults count as configuration, so a workflow whose configured
    # roots are covered by defaults alone needs no job_configuration.
    job_configuration = workflow.resolve_configuration(job_configuration)
    inputs = workflow.workflow_inputs(job_configuration)
    if len(inputs.legacy_roots) > 1:
        raise WorkflowDefinitionError(
            f"Inner workflow '{workflow.name}' has multiple root tasks without "
            f"config_fields ({list(inputs.legacy_roots)}); workflow_task requires exactly one"
        )
    workflow_input = inputs.input_type(workflow)
    input_type: type[Any] = workflow_input if workflow_input is not None else EmptyConfig

    output_type = workflow.get_output_annotation(workflow.result_task_name)

    resolved_name = name if name is not None else workflow.name
    resolved_display_name = display_name if display_name is not None else workflow.display_name
    inner_wf = workflow
    inner_jc = job_configuration
    _takes_input = workflow_input is not None

    class _WorkflowTask(Task[input_type, output_type]):  # type: ignore[valid-type]
        name = resolved_name
        display_name = resolved_display_name
        _inner_workflow = inner_wf
        _inner_job_configuration = inner_jc

        def run(self, input: Any, ctx: ExecutionContext) -> Any:
            cfg = input if _takes_input else EmptyConfig()
            job_config = inner_jc
            if inputs.config_inputs:
                job_config = _with_config_inputs(inner_jc, inputs, input, input_type)
                if not any(inputs.open_fields.values()):
                    cfg = _root_input(inner_wf, inputs, input)
            job = Job(workflow=inner_wf, config=cfg, job_configuration=job_config)
            result_job = Runner().run(job, ctx=ctx)
            if result_job.status == JobStatus.FAILED:
                raise WorkflowTaskError(inner_wf.name, result_job) from result_job.exception
            return result_job.result

    _WorkflowTask.__doc__ = workflow.description
    _WorkflowTask.__name__ = f"WorkflowTask_{resolved_name}"
    _WorkflowTask.__qualname__ = f"WorkflowTask_{resolved_name}"

    return _WorkflowTask
