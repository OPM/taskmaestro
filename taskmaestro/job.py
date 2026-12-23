"""Job: a workflow bound to a specific config, ready to execute."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, TypeAdapter, ValidationError

from taskmaestro.exceptions import WorkflowDefinitionError
from taskmaestro.task import get_input_type
from taskmaestro.workflow import Workflow, accepted_input_types


class JobStatus(StrEnum):
    """Status of a job."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class TaskStatus(StrEnum):
    """Status of an individual task execution."""

    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass
class TaskResult:
    """Record of a single task's execution within a job."""

    task_name: str
    status: TaskStatus
    output: BaseModel | None
    started_at: datetime
    duration_seconds: float
    error: str | None = None
    skip_reason: str | None = None


class EmptyConfig(BaseModel):
    """Sentinel config for workflows where all root tasks use JobConfiguration."""


class JobConfiguration:
    """Per-task configuration values, mapping task names to config field dicts.

    Used to provide static configuration values (from YAML or code) that get
    merged with upstream outputs when constructing task inputs.
    """

    def __init__(self, config: dict[str, dict[str, Any]]) -> None:
        self._config = config

    def get_config_for_task(self, name: str) -> dict[str, Any]:
        """Return config values for a task, or empty dict if none."""
        return dict(self._config.get(name, {}))

    def configured_tasks(self) -> set[str]:
        """Return set of task names that have configuration."""
        return set(self._config.keys())

    def config_fields_for_task(self, name: str) -> set[str]:
        """Return set of field names configured for a task."""
        return set(self._config.get(name, {}).keys())


C = TypeVar("C", bound=BaseModel)


class Job(Generic[C]):
    """A workflow bound to a specific config, ready to execute.

    Generic over C so that job.config retains its concrete type.
    Validates that the config type matches the input type of all root tasks.
    """

    def __init__(
        self,
        workflow: Workflow,
        config: C,
        *,
        job_configuration: JobConfiguration | None = None,
    ) -> None:
        self.workflow = workflow
        self.config: C = config
        # The effective configuration: the workflow's config defaults with the
        # supplied values layered on top. Everything downstream reads this.
        self.job_configuration = workflow.resolve_configuration(job_configuration)
        self.workflow_inputs = workflow.workflow_inputs(self.job_configuration)
        self.status: JobStatus = JobStatus.PENDING
        self.result: BaseModel | None = None
        self.error: str | None = None
        self.exception: Exception | None = None
        self.failed_task: str | None = None
        self.started_at: datetime | None = None
        self.completed_at: datetime | None = None
        self.task_results: list[TaskResult] = []
        self.mapped_item_results: dict[str, list[TaskResult]] = {}

        # Map sources first: their errors are more specific than a generic
        # missing-configuration-field error for the same mapped task.
        self._validate_task_maps()
        self._validate_task_configuration()
        self._validate_root_task_inputs(config)
        self._validate_open_inputs(config)

    @property
    def skipped_tasks(self) -> list[str]:
        """Names of tasks skipped by conditional execution, in execution order."""
        return [
            result.task_name for result in self.task_results if result.status == TaskStatus.SKIPPED
        ]

    def _validate_task_configuration(self) -> None:
        """Ensure every declared configuration field has a supplied value.

        This applies to every task, not only roots: a dependent or mapped task
        whose configuration is missing would otherwise run with an incomplete
        (or, for a single whole-output dependency, the wrong) input.
        """
        for task_name in self.workflow._tasks:
            expected = self.workflow.required_config_fields(task_name)
            if not expected:
                continue
            supplied = (
                self.job_configuration.config_fields_for_task(task_name)
                if self.job_configuration is not None
                else set()
            )
            # Object fields without a value come from the job input instead.
            missing = (
                expected - supplied - self.workflow_inputs.open_fields.get(task_name, frozenset())
            )
            if missing:
                raise WorkflowDefinitionError(
                    f"Task '{task_name}' is missing configuration fields {sorted(missing)}",
                    task_name=task_name,
                    fields=sorted(missing),
                )

    def _validate_root_task_inputs(self, config: C) -> None:
        """Validate that config type matches the input type of all root tasks."""
        # Configured and mapped roots do not consume job.config directly.
        for task_name in self.workflow.input_root_names():
            expected_input = get_input_type(self.workflow._tasks[task_name])
            if (
                not isinstance(config, accepted_input_types(expected_input))
                and not (isinstance(config, EmptyConfig) and _all_optional(expected_input))
                # A merged workflow input carries the root's fields too.
                and not (
                    any(self.workflow_inputs.open_fields.values())
                    and _provides_required(config, expected_input)
                )
            ):
                raise WorkflowDefinitionError(
                    f"Root task '{task_name}' expects input type "
                    f"{expected_input.__name__} but got {type(config).__name__}"
                )

    def _validate_open_inputs(self, config: C) -> None:
        """Ensure the job input supplies every unconnected object input."""
        if any(self.workflow_inputs.open_fields.values()):
            # The job input then carries the inputs of several tasks by name.
            self.workflow_inputs.check_mergeable()
        for task_name, fields in self.workflow_inputs.open_fields.items():
            for field_name in sorted(fields):
                if not hasattr(config, field_name):
                    raise WorkflowDefinitionError(
                        f"Task '{task_name}' needs '{field_name}' from the workflow "
                        "input: connect it, give it a value, or run the workflow "
                        "as a nested task",
                        task_name=task_name,
                        fields=[field_name],
                    )

    def _validate_task_maps(self) -> None:
        """Validate configured map sources and their key/value types."""
        for task_name, task_cls in self.workflow._tasks.items():
            task_map = self.workflow.get_task_map(task_name)
            if task_map is None:
                continue
            if self.job_configuration is None:
                raise WorkflowDefinitionError(
                    f"Mapped task '{task_name}' requires JobConfiguration"
                )
            task_config = self.job_configuration.get_config_for_task(task_name)
            if task_map.over not in task_config:
                raise WorkflowDefinitionError(
                    f"Mapped task '{task_name}' requires configuration field '{task_map.over}'"
                )
            source = task_config[task_map.over]
            if not isinstance(source, Mapping):
                raise WorkflowDefinitionError(
                    f"Configuration field '{task_name}.{task_map.over}' must be a mapping"
                )

            input_type = get_input_type(task_cls)
            input_fields = input_type.model_fields
            # A tuple adapter carries the input model's config while allowing
            # nested BaseModels to retain their own config. Keep field metadata too.
            key_type = input_fields[task_map.key_as].rebuild_annotation()
            value_type = input_fields[task_map.value_as].rebuild_annotation()
            item_adapter: TypeAdapter[Any] = TypeAdapter(
                tuple[key_type, value_type],  # type: ignore[valid-type]
                config=input_type.model_config,
            )
            for key, value in source.items():
                if not isinstance(key, str):
                    raise WorkflowDefinitionError(
                        f"Mapping keys for task '{task_name}' must be strings"
                    )
                try:
                    item_adapter.validate_python((key, value))
                except ValidationError as exc:
                    raise WorkflowDefinitionError(
                        f"Invalid mapping item '{key}' for task '{task_name}': {exc}"
                    ) from exc


def _all_optional(input_type: type[BaseModel]) -> bool:
    """Whether every field of the input model has a default."""
    return not any(field.is_required() for field in input_type.model_fields.values())


def _provides_required(config: object, input_type: type[BaseModel]) -> bool:
    """Whether a merged workflow input supplies every required field of ``input_type``.

    A workflow whose inputs are merged from several tasks gets a generated input
    model; its legacy roots build their own input from the matching fields.
    """
    return all(
        hasattr(config, name)
        for name, field in input_type.model_fields.items()
        if field.is_required()
    )
