"""Workflow (DAG) definition with linear shorthand and builder pattern."""

from __future__ import annotations

import copy
import re
import types
import typing
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date
from pathlib import PurePath
from typing import TYPE_CHECKING, Any, Literal, TypeVar, cast, get_args, get_origin

from pydantic import (
    AliasChoices,
    AliasPath,
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    ValidationError,
    create_model,
)
from pydantic.fields import FieldInfo

if TYPE_CHECKING:
    from taskmaestro.context import ExecutionContext
    from taskmaestro.hooks.base import BaseHook
    from taskmaestro.job import Job, JobConfiguration

from taskmaestro.conditions import (
    BRANCH_FIELD,
    Condition,
    Guard,
    is_switch_task,
    plain_label,
)
from taskmaestro.dependencies import (
    CollectionDependency,
    CollectionRef,
    FirstOfDependency,
    FirstOfRef,
    MemberMode,
    OutputHandle,
    OutputRef,
    OutputReference,
    TaskHandle,
    TaskReference,
)
from taskmaestro.exceptions import (
    CycleDetectedError,
    IncompleteInputError,
    WorkflowDefinitionError,
)
from taskmaestro.mapping import MappedOutput, TaskMap
from taskmaestro.task import (
    Task,
    check_description,
    check_display_name,
    get_input_type,
    get_output_type,
)

O = TypeVar("O", bound=BaseModel)

# Stored dependency types after name resolution:
#   None              — root task
#   str               — single upstream (whole output)
#   tuple[str, str]   — single upstream, specific field
#   dict[str, str | tuple[str, str]]  — fan-in (values may be field refs,
#                                       collections or first_of alternatives)
type DepValue = str | tuple[str, str]
type FanInValue = DepValue | CollectionRef | FirstOfRef
type StoredDeps = dict[str, FanInValue] | str | tuple[str, str] | None


def _extract_upstream_names(deps: StoredDeps) -> set[str]:
    """Return the set of upstream task names referenced by *deps*."""
    if deps is None:
        return set()
    if isinstance(deps, str):
        return {deps}
    if isinstance(deps, tuple):
        return {deps[0]}
    names: set[str] = set()
    for value in deps.values():
        if isinstance(value, CollectionRef | FirstOfRef):
            names.update(ref.task_name for ref in value.output_refs())
        elif isinstance(value, tuple):
            names.add(value[0])
        else:
            names.add(value)
    return names


def _is_union(annotation: Any) -> bool:
    """Return whether *annotation* is either spelling of a union."""
    return get_origin(annotation) in (typing.Union, types.UnionType)


def _is_type_compatible(produced: Any, expected: Any) -> bool:
    """Return whether a produced annotation can be assigned to an expected one.

    Parameterized annotations are compared recursively.  This deliberately
    treats their arguments covariantly: task outputs are validated by Pydantic
    before they cross an edge, so the question here is whether every produced
    value is accepted by the downstream annotation rather than whether a
    mutable container may safely be shared between arbitrary Python callers.
    """
    if expected is Any or produced is Any or produced == expected:
        return True

    # Every possible produced value must be accepted.  Conversely, an expected
    # union only needs one arm which accepts the produced annotation.
    if _is_union(produced):
        return all(_is_type_compatible(option, expected) for option in get_args(produced))
    if _is_union(expected):
        return any(_is_type_compatible(produced, option) for option in get_args(expected))

    produced_origin = get_origin(produced)
    expected_origin = get_origin(expected)
    if produced_origin is not None or expected_origin is not None:
        produced_base = produced_origin or produced
        expected_base = expected_origin or expected
        if not isinstance(produced_base, type) or not isinstance(expected_base, type):
            return False
        if not issubclass(produced_base, expected_base):
            return False

        produced_args = get_args(produced)
        expected_args = get_args(expected)
        if not expected_args:
            return True
        if not produced_args:
            return False

        # A fixed-length tuple can be assigned to tuple[T, ...] when each of
        # its elements can be assigned to T.
        if expected_base is tuple and len(expected_args) == 2 and expected_args[1] is Ellipsis:
            if len(produced_args) == 2 and produced_args[1] is Ellipsis:
                return _is_type_compatible(produced_args[0], expected_args[0])
            return all(_is_type_compatible(arg, expected_args[0]) for arg in produced_args)

        if len(produced_args) != len(expected_args):
            return False
        return all(
            _is_type_compatible(produced_arg, expected_arg)
            for produced_arg, expected_arg in zip(produced_args, expected_args, strict=True)
        )

    if isinstance(produced, type) and isinstance(expected, type):
        return issubclass(produced, expected)
    return False


def _type_name(annotation: Any) -> str:
    """Return a readable, complete name for a runtime or typing annotation."""
    if annotation is Any:
        return "Any"
    if annotation is None or annotation is type(None):
        return "None"
    if annotation is Ellipsis:
        return "..."
    if _is_union(annotation):
        return " | ".join(_type_name(arg) for arg in get_args(annotation))
    origin = get_origin(annotation)
    if origin is not None:
        origin_name = getattr(origin, "__name__", str(origin).removeprefix("typing."))
        return f"{origin_name}[{', '.join(_type_name(arg) for arg in get_args(annotation))}]"
    return getattr(annotation, "__name__", str(annotation))


_MISSING_VALUE: Any = object()


def _accepts_truthiness(annotation: Any) -> bool:
    """Return whether a field may be guarded with truthy/falsy conditions.

    Only ``bool``, ``Literal`` booleans and optional fields qualify. For
    non-bool values the guard tests ``is not None`` (see ``Guard.matches``),
    so it never depends on Python's truthiness of arbitrary values.
    """
    if annotation is None or annotation is Any or annotation is bool:
        return True
    if get_origin(annotation) is Literal:
        return all(isinstance(arg, bool) for arg in get_args(annotation))
    if _is_union(annotation):
        return type(None) in get_args(annotation)
    return False


def _accepts_field_name(name: str, info: FieldInfo, config: Mapping[str, Any]) -> bool:
    """Return whether the input model accepts a value keyed by the field name.

    The runner builds task input from configuration keyed by field name, so an
    aliased field only accepts it when the model populates by name or the name
    itself is one of the validation aliases.
    """
    if config.get("populate_by_name") or config.get("validate_by_name"):
        return True
    alias = info.validation_alias if info.validation_alias is not None else info.alias
    if alias is None:
        return True
    choices = alias.choices if isinstance(alias, AliasChoices) else [alias]
    return any(
        (choice.path if isinstance(choice, AliasPath) else [choice]) == [name]
        for choice in choices
    )


_NO_VALUE: Any = object()


def _config_input(info: FieldInfo, value: Any = _NO_VALUE) -> FieldInfo:
    """A copy of a field that is read by its own name, as config values are.

    ``value`` becomes the default; without it the field keeps its own.
    """
    default: dict[str, Any] = {}
    if value is not _NO_VALUE:
        default["default"] = value
    elif info.default_factory is not None:
        default["default_factory"] = info.default_factory
    elif not info.is_required():
        default["default"] = info.default
    return FieldInfo.from_annotated_attribute(
        info.rebuild_annotation(),
        Field(
            **default,
            title=info.title,
            description=info.description,
            examples=info.examples,
            json_schema_extra=info.json_schema_extra,
        ),
    )


def is_object_annotation(annotation: Any) -> bool:
    """Return whether a field annotation is an :class:`ObjectModel` (a live object)."""
    from taskmaestro.object_model import ObjectModel

    return isinstance(annotation, type) and issubclass(annotation, ObjectModel)


# Set on a generated workflow input that only adds inputs with a default to the
# input type of the root task, which can then be given as it is.
_ROOT_INPUT_TYPE = "__workflow_root_input_type__"
# Set on a generated workflow input: the names of the config inputs with a default.
_DEFAULTED_INPUTS = "__workflow_defaulted_inputs__"


def accepted_input_types(input_type: type[Any]) -> tuple[type[Any], ...]:
    """The types whose instances can be the whole input of a task."""
    types = [input_type]
    while (root := getattr(types[-1], _ROOT_INPUT_TYPE, None)) is not None:
        types.append(root)
    return tuple(types)


def _defaulted_inputs(input_type: type[Any]) -> frozenset[str]:
    """Inputs that keep the value of a nested workflow unless configured or connected.

    An unconfigured root does not take these from the job input, where the same
    name can belong to another task.
    """
    names: frozenset[str] = getattr(input_type, _DEFAULTED_INPUTS, frozenset())
    return names


def _alias_path(name: str, info: FieldInfo) -> list[str]:
    """The keys under which a model reads an aliased field from a dict.

    Takes the first alias choice whose path has only string keys; a path into
    a list cannot be built from a single value, so the field name is used.
    """
    alias = info.validation_alias if info.validation_alias is not None else info.alias
    choices = alias.choices if isinstance(alias, AliasChoices) else [alias]
    for choice in choices:
        path = choice.path if isinstance(choice, AliasPath) else [choice]
        if all(isinstance(key, str) for key in path):
            return cast(list[str], path)
    return [name]


def _keyed_for_validation(
    input_type: type[BaseModel], values: Mapping[str, Any]
) -> dict[str, Any]:
    """Key values given by field name the way ``input_type`` validates them.

    A field that the model does not accept by name gets its alias instead.
    """
    data: dict[str, Any] = {}
    for name, value in values.items():
        info = input_type.model_fields[name]
        path = (
            [name]
            if _accepts_field_name(name, info, input_type.model_config)
            else _alias_path(name, info)
        )
        target = data
        for key in path[:-1]:
            target = target.setdefault(key, {})
        target[path[-1]] = value
    return data


def root_input(values: Any, input_type: type[BaseModel]) -> BaseModel:
    """Build the input of an unconfigured root from a merged workflow input."""
    defaulted = _defaulted_inputs(input_type)
    return input_type.model_validate(
        _keyed_for_validation(
            input_type,
            {
                name: getattr(values, name)
                for name in input_type.model_fields
                if name not in defaulted and hasattr(values, name)
            },
        )
    )


@dataclass(frozen=True)
class InputConflict:
    """Two inputs of a workflow with the same name but different types."""

    message: str
    task_name: str
    field_name: str

    def error(self) -> WorkflowDefinitionError:
        """Return the error to raise when the inputs must be merged."""
        return WorkflowDefinitionError(
            self.message, task_name=self.task_name, fields=[self.field_name]
        )


@dataclass(frozen=True)
class WorkflowInputs:
    """The inputs a workflow takes from its job input (``job.config``).

    ``open_fields`` maps each task to the required object fields it takes from
    the job input because they are neither connected nor given a value.
    ``legacy_roots`` are unconfigured roots that receive the whole job input.
    ``config_inputs`` maps an input name to the ``(task, field)`` of a config
    field (or map source). It is required when the field is and has no value;
    otherwise the value (or the field's own default) is the default. Only a task
    wrapping the workflow takes these; a job has them in its ``JobConfiguration``.
    ``fields`` holds one annotation per input; objects are merged by name.
    ``conflict`` is the first input whose name another input has with another
    type; the inputs then cannot be merged into one model (``check_mergeable``).
    """

    fields: dict[str, FieldInfo]
    open_fields: dict[str, frozenset[str]]
    legacy_roots: tuple[str, ...]
    config_inputs: dict[str, tuple[str, str]] = field(default_factory=dict)
    conflict: InputConflict | None = None

    def check_mergeable(self) -> None:
        """Raise WorkflowDefinitionError if two inputs with one name differ in type.

        Only a merged input needs this: separate legacy roots each get their own
        input, so their fields may share a name with another type.
        """
        if self.conflict is not None:
            raise self.conflict.error()

    def input_type(self, workflow: Workflow) -> type[BaseModel] | None:
        """Return the input model of the workflow, or None when it takes no input.

        A workflow whose only inputs come from a single legacy root keeps that
        root's input type. With config inputs that all have a default, instances
        of the root's input type are still accepted (``accepted_input_types``).

        Raises:
            WorkflowDefinitionError: Two inputs with the same name have
                different types (see ``check_mergeable``).
        """
        self.check_mergeable()
        if not self.fields:
            return None
        root_type: type[BaseModel] | None = None
        if len(self.legacy_roots) == 1 and not any(self.open_fields.values()):
            root_type = get_input_type(workflow._tasks[self.legacy_roots[0]])
            if not self.config_inputs:
                return root_type
            if any(self.fields[name].is_required() for name in self.config_inputs):
                root_type = None
        definitions: dict[str, Any] = {
            name: (info.annotation, info) for name, info in self.fields.items()
        }
        input_type = cast(
            type[BaseModel],
            create_model(
                f"{workflow.name.title().replace('_', '').replace('-', '')}Input",
                __config__=ConfigDict(arbitrary_types_allowed=True),
                **definitions,
            ),
        )
        defaulted = [name for name in self.config_inputs if not self.fields[name].is_required()]
        setattr(input_type, _DEFAULTED_INPUTS, frozenset(defaulted))
        if root_type is not None:
            setattr(input_type, _ROOT_INPUT_TYPE, root_type)
        return input_type


def config_field_adapter(input_type: type[BaseModel], field_name: str) -> TypeAdapter[Any]:
    """Return an adapter for one input field, wrapped in a 1-tuple.

    Same tuple-adapter trick as map items: keeps the model config and field
    metadata (constraints) without validating sibling fields. Validate and dump
    values as ``(value,)``.
    """
    return TypeAdapter(
        tuple[input_type.model_fields[field_name].rebuild_annotation()],  # type: ignore[misc, arg-type]
        config=input_type.model_config,
    )


class Workflow:
    """A DAG of tasks. Linear pipelines are a special case."""

    def __init__(
        self,
        name: str,
        tasks: list[type[Task[Any, Any]]] | None = None,
        *,
        result_task: type[Task[Any, Any]] | None = None,
        display_name: str | None = None,
        description: str | None = None,
    ) -> None:
        """Linear shorthand: auto-chain tasks[0] -> tasks[1] -> ... -> tasks[N].

        ``display_name`` is an optional human-readable label; ``name`` remains
        the identifier. ``description`` is an optional short text on what the
        workflow is for. For DAG construction, use Workflow.builder() instead.
        """
        check_display_name(display_name, f"workflow '{name}'")
        check_description(description, f"workflow '{name}'")
        self.name = name
        self.display_name = display_name
        self.description = description
        self._tasks: dict[str, type[Task[Any, Any]]] = {}
        self._display_names: dict[str, str] = {}
        self._dependencies: dict[str, StoredDeps] = {}
        self._config_fields: dict[str, set[str]] = {}
        self._config_defaults: dict[str, dict[str, Any]] = {}
        self._task_maps: dict[str, TaskMap] = {}
        self._guards: dict[str, Guard] = {}
        self._result_task_name: str | None = None

        if tasks is not None:
            if not tasks:
                raise WorkflowDefinitionError(
                    f"Workflow '{name}' was given an empty task list; "
                    "pass at least one task or use Workflow.builder()"
                )
            for i, task_cls in enumerate(tasks):
                if task_cls.name in self._tasks:
                    raise WorkflowDefinitionError(f"Duplicate task name '{task_cls.name}'")
                self._tasks[task_cls.name] = task_cls
                if i == 0:
                    self._dependencies[task_cls.name] = None
                else:
                    prev = tasks[i - 1]
                    self._dependencies[task_cls.name] = prev.name
            self._result_task_name = result_task.name if result_task is not None else None
            self._validate()
        elif result_task is not None:
            self._result_task_name = result_task.name

    @classmethod
    def builder(
        cls,
        name: str,
        *,
        result_task: type[Task[Any, Any]] | str | None = None,
        display_name: str | None = None,
        description: str | None = None,
    ) -> WorkflowBuilder:
        """Return a builder for DAG construction."""
        return WorkflowBuilder(
            name, result_task=result_task, display_name=display_name, description=description
        )

    def run(
        self,
        input: BaseModel,
        *,
        task_config: JobConfiguration | dict[str, dict[str, Any]] | None = None,
        hooks: list[BaseHook] | None = None,
        ctx: ExecutionContext | None = None,
        timeout_seconds: float | None = None,
    ) -> Job[Any]:
        """Create and run a job with sensible defaults.

        ``task_config`` accepts either an existing :class:`JobConfiguration`
        or the nested dictionary used to construct one. Use :class:`Runner`
        and :class:`Job` directly when more control over their lifecycle is
        required.
        """
        from taskmaestro.job import Job, JobConfiguration
        from taskmaestro.runner import Runner

        job_configuration = (
            task_config
            if isinstance(task_config, JobConfiguration)
            else JobConfiguration(task_config)
            if task_config is not None
            else None
        )
        job = Job(self, input, job_configuration=job_configuration)
        return Runner(hooks=hooks).run(job, ctx=ctx, timeout_seconds=timeout_seconds)

    def topological_order(self) -> list[tuple[str, type[Task[Any, Any]]]]:
        """Return (name, task_class) pairs in a valid execution order (Kahn's algorithm)."""
        in_degree: dict[str, int] = {name: 0 for name in self._tasks}
        adjacency: dict[str, list[str]] = {name: [] for name in self._tasks}

        for name in self._dependencies:
            for upstream in self._upstream_names(name):
                in_degree[name] += 1
                adjacency[upstream].append(name)

        queue = [name for name, deg in in_degree.items() if deg == 0]
        result: list[tuple[str, type[Task[Any, Any]]]] = []

        while queue:
            queue.sort()
            current = queue.pop(0)
            result.append((current, self._tasks[current]))
            for neighbor in adjacency[current]:
                in_degree[neighbor] -= 1
                if in_degree[neighbor] == 0:
                    queue.append(neighbor)

        return result

    @property
    def result_task(self) -> type[Task[Any, Any]]:
        """The task whose output becomes job.result."""
        if self._result_task_name is None:
            raise WorkflowDefinitionError("No result task set")
        return self._tasks[self._result_task_name]

    @property
    def result_task_name(self) -> str:
        """The registered name of the result task."""
        if self._result_task_name is None:
            raise WorkflowDefinitionError("No result task set")
        return self._result_task_name

    @property
    def title(self) -> str:
        """The workflow's display name, falling back to its name."""
        return self.display_name or self.name

    def task_display_name(self, task_name: str) -> str:
        """Return a task's display name: instance override, then class, then name."""
        override = self._display_names.get(task_name)
        if override is not None:
            return override
        task_cls = self._tasks[task_name]
        return task_cls.display_name or task_name

    def instance_display_name(self, task_name: str) -> str | None:
        """Return the display name set for this task instance, if any."""
        return self._display_names.get(task_name)

    def get_dependencies(self, task_name: str) -> StoredDeps:
        """Return the dependency spec for a task."""
        return self._dependencies[task_name]

    def get_guard(self, task_name: str) -> Guard | None:
        """Return the guard (``when=``) of a task, or ``None`` if it always runs."""
        return self._guards.get(task_name)

    def is_conditional(self, task_name: str) -> bool:
        """Return whether a task has a guard."""
        return task_name in self._guards

    def is_switch(self, task_name: str) -> bool:
        """Return whether a task is a switch task selecting between branches."""
        return is_switch_task(self._tasks[task_name])

    def _upstream_names(self, task_name: str) -> set[str]:
        """Return the data upstreams of a task plus the source of its guard."""
        names = _extract_upstream_names(self._dependencies[task_name])
        guard = self._guards.get(task_name)
        if guard is not None:
            names.add(guard.ref.task_name)
        return names

    def get_config_fields(self, task_name: str) -> set[str]:
        """Return the set of config field names for a task, or empty set."""
        return self._config_fields.get(task_name, set())

    def required_config_fields(self, task_name: str) -> set[str]:
        """Return the config fields a job must supply.

        Fields whose input model field has a default may be omitted; the map
        source of a mapped task is always required.
        """
        fields = self.get_config_fields(task_name)
        if not fields:
            return set()
        model_fields = get_input_type(self._tasks[task_name]).model_fields
        task_map = self._task_maps.get(task_name)
        return {
            name
            for name in fields
            if (task_map is not None and name == task_map.over)
            or name not in model_fields
            or model_fields[name].is_required()
        }

    def get_config_defaults(self, task_name: str) -> dict[str, Any]:
        """Return a copy of the per-instance config defaults for a task (empty if none)."""
        return copy.deepcopy(self._config_defaults.get(task_name, {}))

    def resolve_configuration(
        self, job_configuration: JobConfiguration | None
    ) -> JobConfiguration | None:
        """Layer the run-time configuration over this workflow's config defaults.

        Supplied values win. Returns ``job_configuration`` unchanged when the
        workflow has no defaults, so existing workflows are unaffected.
        """
        if not self._config_defaults:
            return job_configuration
        from taskmaestro.job import JobConfiguration

        names = set(self._config_defaults)
        if job_configuration is not None:
            names |= job_configuration.configured_tasks()
        return JobConfiguration(
            {
                name: {
                    **self.get_config_defaults(name),
                    **(
                        job_configuration.get_config_for_task(name)
                        if job_configuration is not None
                        else {}
                    ),
                }
                for name in names
            }
        )

    def get_task_map(self, task_name: str) -> TaskMap | None:
        """Return the mapping declaration for a task, if it is mapped."""
        return self._task_maps.get(task_name)

    def is_mapped_task(self, task_name: str) -> bool:
        """Return whether a registered task expands over configured items."""
        return task_name in self._task_maps

    def input_root_names(self) -> list[str]:
        """Return the root tasks that consume the job input, in declaration order.

        These are tasks without dependencies that are neither configured
        (``config_fields``) nor mapped; configured and mapped roots take their
        input from the ``JobConfiguration`` instead.
        """
        return [
            name
            for name, deps in self._dependencies.items()
            if deps is None and not self.get_config_fields(name) and not self.is_mapped_task(name)
        ]

    def workflow_inputs(self, job_configuration: JobConfiguration | None = None) -> WorkflowInputs:
        """Return the inputs this workflow takes from the job input.

        A required object input (an :class:`ObjectModel` such as a live
        connection) that is not connected to an upstream task and has no value
        in ``job_configuration`` comes from the job input; when the workflow is
        wrapped as a task it becomes an input of that task. Inputs with the same
        name are shared and must have the same type to be merged; a clash is
        recorded in ``conflict`` and raised when a merged input is needed.

        Other config fields and map sources are inputs of the wrapping task
        only, with the value in ``job_configuration`` as their default. They are
        never shared, since equal names (two ``start_md``) need not mean equal
        values: a name that several tasks use is prefixed with the task name
        (``<task>_<field>``). Names do not depend on which fields have a value.

        Raises:
            WorkflowDefinitionError: A prefixed name is already an input.
        """
        configuration = self.resolve_configuration(job_configuration)
        legacy_roots = tuple(self.input_root_names())
        fields: dict[str, FieldInfo] = {}
        owners: dict[str, str] = {}
        open_fields: dict[str, frozenset[str]] = {}
        conflicts: list[InputConflict] = []

        def add(task_name: str, field_name: str, info: FieldInfo) -> None:
            existing = fields.get(field_name)
            if existing is None:
                fields[field_name] = info
                owners[field_name] = task_name
                return
            if existing.annotation != info.annotation:
                conflicts.append(
                    InputConflict(
                        f"Workflow input '{field_name}' is {_type_name(existing.annotation)} "
                        f"for task '{owners[field_name]}' but {_type_name(info.annotation)} "
                        f"for task '{task_name}'",
                        task_name,
                        field_name,
                    )
                )
                return
            if not info.is_required():
                return
            if not existing.is_required():
                fields[field_name] = info

        for task_name in legacy_roots:
            root_type = get_input_type(self._tasks[task_name])
            for field_name, info in root_type.model_fields.items():
                if field_name not in _defaulted_inputs(root_type):
                    add(task_name, field_name, info)
        for task_name, deps in self._dependencies.items():
            if task_name in legacy_roots or isinstance(deps, tuple):
                continue
            if isinstance(deps, str) and not self.get_config_fields(task_name):
                continue
            input_type = get_input_type(self._tasks[task_name])
            covered = (
                configuration.config_fields_for_task(task_name)
                if configuration is not None
                else set()
            )
            if isinstance(deps, dict):
                covered = covered | set(deps)
            elif isinstance(deps, str):
                covered = covered | set(self.get_output_annotation(deps).model_fields)
            task_map = self.get_task_map(task_name)
            if task_map is not None:
                covered = covered | {task_map.key_as, task_map.value_as}
            names = frozenset(
                field_name
                for field_name, info in input_type.model_fields.items()
                if field_name not in covered
                and info.is_required()
                and is_object_annotation(info.annotation)
            )
            if names:
                open_fields[task_name] = names
                for field_name in sorted(names):
                    add(task_name, field_name, input_type.model_fields[field_name])
        config_inputs = self._config_inputs(configuration, open_fields, fields)
        return WorkflowInputs(
            fields,
            open_fields,
            legacy_roots,
            config_inputs,
            conflicts[0] if conflicts else None,
        )

    def _config_inputs(
        self,
        configuration: JobConfiguration | None,
        open_fields: Mapping[str, frozenset[str]],
        fields: dict[str, FieldInfo],
    ) -> dict[str, tuple[str, str]]:
        """Name the config fields and add them to ``fields``."""
        found: list[tuple[str, str, FieldInfo]] = []
        for task_name, task in self._tasks.items():
            model_fields = get_input_type(task).model_fields
            values = (
                configuration.get_config_for_task(task_name) if configuration is not None else {}
            )
            task_map = self.get_task_map(task_name)
            if task_map is not None:
                item = model_fields[task_map.value_as]
                source = FieldInfo.from_annotation(
                    dict[str, item.rebuild_annotation()]  # type: ignore[misc, arg-type]
                )
                # Objects given in the configuration are fixed there
                if task_map.over not in values or not is_object_annotation(item.annotation):
                    value = values.get(task_map.over, _NO_VALUE)
                    found.append((task_name, task_map.over, _config_input(source, value)))
            names = self.get_config_fields(task_name) - open_fields.get(task_name, frozenset())
            for name, info in model_fields.items():
                if name not in names or (task_map is not None and name == task_map.over):
                    continue
                if is_object_annotation(info.annotation):
                    continue
                value = values.get(name, _NO_VALUE)
                found.append((task_name, name, _config_input(info, value)))

        uses = Counter([*fields, *(field_name for _, field_name, _ in found)])
        taken = set(fields)
        names_of: dict[tuple[str, str], str] = {}
        # Required inputs get their name first; the others can stay fixed instead
        for task_name, field_name, info in sorted(found, key=lambda f: not f[2].is_required()):
            name = field_name
            if uses[field_name] > 1:
                name = f"{re.sub(r'[^0-9a-zA-Z_]', '_', task_name)}_{field_name}"
            if name in taken:
                if not info.is_required():
                    continue
                raise WorkflowDefinitionError(
                    f"Workflow input '{name}' for '{task_name}.{field_name}' is already "
                    "the name of another input; rename the task",
                    task_name=task_name,
                    fields=[field_name],
                )
            taken.add(name)
            names_of[task_name, field_name] = name

        inputs: dict[str, tuple[str, str]] = {}
        for task_name, field_name, info in found:
            input_name = names_of.get((task_name, field_name))
            if input_name is not None:
                fields[input_name] = info
                inputs[input_name] = (task_name, field_name)
        return inputs

    def get_output_annotation(self, task_name: str) -> Any:
        """Return a task instance's effective output annotation."""
        output_type = get_output_type(self._tasks[task_name])
        if self.is_mapped_task(task_name):
            return MappedOutput[output_type]  # type: ignore[valid-type]
        return output_type

    def _validate(self) -> None:
        self._validate_unique_names()
        self._validate_references()
        self._validate_acyclic()
        self._validate_task_maps()
        self._validate_config_defaults()
        self._validate_guards()
        self._validate_types()
        self._validate_result_task()

    def _validate_unique_names(self) -> None:
        """Duplicate task names are rejected at registration time.

        Both ``Workflow(tasks=[...])`` and ``WorkflowBuilder.add_task`` check
        before inserting into ``_tasks``, so by the time validation runs the
        mapping is guaranteed to be unique.  Kept as an explicit step so the
        validation order documented in AGENTS.md remains visible here.
        """

    def _validate_references(self) -> None:
        """Ensure all dependency references point to registered task names."""
        for name, deps in self._dependencies.items():
            for upstream in _extract_upstream_names(deps):
                if upstream not in self._tasks:
                    raise WorkflowDefinitionError(
                        f"Task '{name}' depends on '{upstream}', "
                        f"which is not registered in the workflow"
                    )
        for name, guard in self._guards.items():
            if guard.ref.task_name not in self._tasks:
                raise WorkflowDefinitionError(
                    f"Condition of task '{name}' refers to '{guard.ref.task_name}', "
                    f"which is not registered in the workflow"
                )

    def _validate_acyclic(self) -> None:
        """Detect cycles via DFS. Raise CycleDetectedError."""
        WHITE, GRAY, BLACK = 0, 1, 2
        color: dict[str, int] = {name: WHITE for name in self._tasks}

        def _build_adjacency() -> dict[str, list[str]]:
            adj: dict[str, list[str]] = {name: [] for name in self._tasks}
            for name in self._dependencies:
                for upstream in self._upstream_names(name):
                    adj[upstream].append(name)
            return adj

        adjacency = _build_adjacency()

        def dfs(node: str) -> None:
            color[node] = GRAY
            for neighbor in adjacency[node]:
                if color[neighbor] == GRAY:
                    raise CycleDetectedError(f"Cycle detected involving task '{neighbor}'")
                if color[neighbor] == WHITE:
                    dfs(neighbor)
            color[node] = BLACK

        for node in self._tasks:
            if color[node] == WHITE:
                dfs(node)

    def _validate_task_maps(self) -> None:
        """Validate mapped input fields and their sources."""
        for task_name, task_map in self._task_maps.items():
            input_type = get_input_type(self._tasks[task_name])
            fields = input_type.model_fields
            for map_field in (task_map.key_as, task_map.value_as):
                if map_field not in fields:
                    raise WorkflowDefinitionError(
                        f"Map field '{map_field}' not found on {input_type.__name__} "
                        f"(input of '{task_name}')"
                    )
            if not _is_type_compatible(str, fields[task_map.key_as].annotation):
                raise WorkflowDefinitionError(
                    f"Map key field '{task_name}.{task_map.key_as}' must accept strings"
                )

            config_fields = self.get_config_fields(task_name)
            reserved = {task_map.key_as, task_map.value_as, task_map.over}
            overlap = reserved & config_fields
            if overlap:
                raise WorkflowDefinitionError(
                    f"Mapped task '{task_name}' fields {sorted(overlap)} cannot also be "
                    "config_fields"
                )

            deps = self._dependencies[task_name]
            if deps is None:
                dependency_fields: set[str] = set()
            elif isinstance(deps, dict):
                dependency_fields = set(deps)
            else:
                raise WorkflowDefinitionError(
                    f"Mapped task '{task_name}' requires named field dependencies"
                )
            injected = {task_map.key_as, task_map.value_as}
            overlap = injected & dependency_fields
            if overlap:
                raise WorkflowDefinitionError(
                    f"Mapped task '{task_name}' fields {sorted(overlap)} cannot also be "
                    "dependencies"
                )
            covered = dependency_fields | config_fields | injected
            for field_name, field_info in fields.items():
                if field_name not in covered and field_info.is_required():
                    raise IncompleteInputError(
                        f"Required field '{field_name}' on {input_type.__name__} is not "
                        f"covered for mapped task '{task_name}'"
                    )

    def _validate_config_defaults(self) -> None:
        """Check that config defaults target declared config fields with matching types.

        Each value is checked against its field's type only. Validators that need
        the whole input run when the task input is assembled, as for any
        run-time configuration value.
        """
        for task_name, defaults in self._config_defaults.items():
            input_type = get_input_type(self._tasks[task_name])
            config_fields = self.get_config_fields(task_name)
            for field_name, value in defaults.items():
                if field_name not in config_fields:
                    raise WorkflowDefinitionError(
                        f"Config default '{task_name}.{field_name}' is not listed in config_fields"
                    )
                field_info = input_type.model_fields.get(field_name)
                if field_info is None:
                    raise WorkflowDefinitionError(
                        f"Config default '{task_name}.{field_name}' is not a field of "
                        f"{input_type.__name__}"
                    )
                if not _accepts_field_name(field_name, field_info, input_type.model_config):
                    raise WorkflowDefinitionError(
                        f"Config default '{task_name}.{field_name}' targets an aliased field; "
                        "configuration is supplied by field name, so enable "
                        f"populate_by_name on {input_type.__name__}"
                    )
                adapter = config_field_adapter(input_type, field_name)
                try:
                    adapter.validate_python((copy.deepcopy(value),))
                except ValidationError as exc:
                    raise WorkflowDefinitionError(
                        f"Invalid config default '{task_name}.{field_name}': {exc}"
                    ) from exc

    def _validate_types(self) -> None:
        """Validate type compatibility for all edges."""
        for name, deps in self._dependencies.items():
            task_cls = self._tasks[name]
            cf = self._config_fields.get(name, set())
            if deps is None:
                # Root task — validated at Job creation time, or via config_fields
                if cf:
                    downstream_input = get_input_type(task_cls)
                    model_fields = downstream_input.model_fields
                    # Unknown names first: a misspelled field also leaves the
                    # intended one uncovered, and the typo is the real error.
                    for field_name in cf:
                        if field_name not in model_fields:
                            raise WorkflowDefinitionError(
                                f"Config field '{field_name}' not found on "
                                f"{downstream_input.__name__} (input of '{name}')"
                            )
                    # Validate config_fields cover all required input fields
                    task_map = self.get_task_map(name)
                    map_fields = (
                        {task_map.key_as, task_map.value_as} if task_map is not None else set()
                    )
                    for field_name, field_info in model_fields.items():
                        # Unconnected objects come from the workflow input.
                        if (
                            field_name not in cf | map_fields
                            and field_info.is_required()
                            and not is_object_annotation(field_info.annotation)
                        ):
                            raise IncompleteInputError(
                                f"Required field '{field_name}' on "
                                f"{downstream_input.__name__} is not covered by "
                                f"config_fields for root task '{name}'"
                            )
                continue
            elif isinstance(deps, str):
                # Single dependency (whole output)
                upstream_output = self.get_output_annotation(deps)
                downstream_input = get_input_type(task_cls)
                if cf:
                    if self.is_mapped_task(deps):
                        raise WorkflowDefinitionError(
                            f"Mapped upstream task '{deps}' must be connected through "
                            "a named input field"
                        )
                    # With config_fields: check upstream output fields exist in
                    # downstream input with compatible types, and that upstream
                    # fields + config_fields cover all required fields
                    up_fields = upstream_output.model_fields
                    down_fields = downstream_input.model_fields
                    # Validate config field names exist on the model
                    for field_name in cf:
                        if field_name not in down_fields:
                            raise WorkflowDefinitionError(
                                f"Config field '{field_name}' not found on "
                                f"{downstream_input.__name__} (input of '{name}')"
                            )
                    # Check upstream output fields that match downstream input
                    for field_name, field_info in up_fields.items():
                        if field_name in down_fields and field_name not in cf:
                            up_annotation = field_info.annotation
                            down_annotation = down_fields[field_name].annotation
                            if (
                                up_annotation is not None
                                and down_annotation is not None
                                and not _is_type_compatible(up_annotation, down_annotation)
                            ):
                                raise WorkflowDefinitionError(
                                    f"Type mismatch: {deps}.{field_name} is "
                                    f"{_type_name(up_annotation)} but {name}.{field_name} "
                                    f"expects {_type_name(down_annotation)}"
                                )
                    # Check all required fields are covered by upstream or config
                    covered = set(up_fields.keys()) | cf
                    for field_name, field_info in down_fields.items():
                        # Unconnected objects come from the workflow input.
                        if (
                            field_name not in covered
                            and field_info.is_required()
                            and not is_object_annotation(field_info.annotation)
                        ):
                            raise IncompleteInputError(
                                f"Required field '{field_name}' on "
                                f"{downstream_input.__name__} is not covered by "
                                f"upstream output or config_fields"
                            )
                else:
                    if not any(
                        _is_type_compatible(upstream_output, accepted)
                        for accepted in accepted_input_types(downstream_input)
                    ):
                        raise WorkflowDefinitionError(
                            f"Type mismatch: {deps} outputs "
                            f"{_type_name(upstream_output)} but {name} expects "
                            f"{_type_name(downstream_input)}"
                        )
            elif isinstance(deps, tuple):
                # Single dependency, specific output field
                upstream_name, field_name = deps
                if cf:
                    # The routed field value becomes the whole task input, so
                    # there is nothing to merge configuration values into.
                    raise WorkflowDefinitionError(
                        f"Task '{name}' depends on the output field "
                        f"'{upstream_name}.{field_name}' and cannot also declare "
                        f"config_fields; use a named dependency such as "
                        f"depends_on={{'<input_field>': ({upstream_name!r}, {field_name!r})}}"
                    )
                upstream_output = self.get_output_annotation(upstream_name)
                upstream_fields = upstream_output.model_fields
                if field_name not in upstream_fields:
                    raise WorkflowDefinitionError(
                        f"Field '{field_name}' not found on "
                        f"{upstream_output.__name__} (output of {upstream_name})"
                    )
                field_annotation = upstream_fields[field_name].annotation
                downstream_input = get_input_type(task_cls)
                if field_annotation is not None and not any(
                    _is_type_compatible(field_annotation, accepted)
                    for accepted in accepted_input_types(downstream_input)
                ):
                    raise WorkflowDefinitionError(
                        f"Type mismatch: {upstream_name}.{field_name} is "
                        f"{_type_name(field_annotation)} but {name} expects "
                        f"{_type_name(downstream_input)}"
                    )
            elif isinstance(deps, dict):
                # Fan-in: validate each field
                downstream_input = get_input_type(task_cls)
                assert issubclass(downstream_input, BaseModel)  # guaranteed by Task[I, O] bound
                model_fields = downstream_input.model_fields
                # Check that every mapped field exists and types match
                for field_name, upstream_ref in deps.items():
                    if field_name not in model_fields:
                        raise WorkflowDefinitionError(
                            f"Fan-in field '{field_name}' not found on {downstream_input.__name__}"
                        )
                    field_annotation = model_fields[field_name].annotation
                    if field_name in cf:
                        kind = (
                            "a collection"
                            if isinstance(upstream_ref, CollectionRef)
                            else "a first_of"
                            if isinstance(upstream_ref, FirstOfRef)
                            else "a named"
                        )
                        raise WorkflowDefinitionError(
                            f"Field '{field_name}' on task '{name}' is supplied by both "
                            f"{kind} dependency and config_fields"
                        )
                    if isinstance(upstream_ref, CollectionRef):
                        deps[field_name] = self._validate_collection(
                            name,
                            field_name,
                            field_annotation,
                            upstream_ref,
                        )
                        continue
                    if isinstance(upstream_ref, FirstOfRef):
                        self._validate_first_of(name, field_name, field_annotation, upstream_ref)
                        continue
                    if isinstance(upstream_ref, tuple):
                        up_name, up_field = upstream_ref
                        up_output = self.get_output_annotation(up_name)
                        up_fields = up_output.model_fields
                        if up_field not in up_fields:
                            raise WorkflowDefinitionError(
                                f"Field '{up_field}' not found on "
                                f"{up_output.__name__} (output of {up_name})"
                            )
                        resolved_type = up_fields[up_field].annotation
                    else:
                        resolved_type = self.get_output_annotation(upstream_ref)
                        if self.is_mapped_task(upstream_ref) and not _is_type_compatible(
                            resolved_type, field_annotation
                        ):
                            root_type = resolved_type.model_fields["root"].annotation
                            if root_type is not None and _is_type_compatible(
                                root_type, field_annotation
                            ):
                                deps[field_name] = (upstream_ref, "root")
                                resolved_type = root_type
                    if (
                        field_annotation is not None
                        and resolved_type is not None
                        and not _is_type_compatible(resolved_type, field_annotation)
                    ):
                        raise WorkflowDefinitionError(
                            f"Fan-in type mismatch: {upstream_ref} outputs "
                            f"{_type_name(resolved_type)} but field '{field_name}' "
                            f"on {downstream_input.__name__} expects "
                            f"{_type_name(field_annotation)}"
                        )
                # Validate config field names exist on the model
                for field_name in cf:
                    if field_name not in model_fields:
                        raise WorkflowDefinitionError(
                            f"Config field '{field_name}' not found on "
                            f"{downstream_input.__name__} (input of '{name}')"
                        )
                # Check all required fields are covered by deps or config_fields
                task_map = self.get_task_map(name)
                map_fields = (
                    {task_map.key_as, task_map.value_as} if task_map is not None else set()
                )
                covered = set(deps.keys()) | cf | map_fields
                for field_name, field_info in model_fields.items():
                    # Unconnected objects come from the workflow input.
                    if (
                        field_name not in covered
                        and field_info.is_required()
                        and not is_object_annotation(field_info.annotation)
                    ):
                        raise IncompleteInputError(
                            f"Required field '{field_name}' on "
                            f"{downstream_input.__name__} is not mapped to any "
                            f"upstream task"
                        )

    def _resolve_output_ref_type(self, ref: OutputRef) -> Any:
        """Resolve the type produced by an output reference."""
        output_type = self.get_output_annotation(ref.task_name)
        if ref.output_field is None:
            return output_type
        if ref.output_field not in output_type.model_fields:
            raise WorkflowDefinitionError(
                f"Field '{ref.output_field}' not found on {output_type.__name__} "
                f"(output of {ref.task_name})"
            )
        return output_type.model_fields[ref.output_field].annotation

    def _validate_collection(
        self,
        task_name: str,
        field_name: str,
        field_annotation: Any,
        collection: CollectionRef,
    ) -> CollectionRef:
        """Validate a collection dependency and resolve how each member is added.

        A member whose value is an element is added as one item. Otherwise a
        ``list[T]`` (list collections only) or ``dict[str, T]`` member is
        flattened into the collection; a whole mapped-task output is flattened
        through its ``root`` dictionary. Returns the collection with resolved
        member modes and references.
        """
        origin = get_origin(field_annotation)
        args = get_args(field_annotation)
        keyed = collection.kind == "keyed"
        if not keyed:
            if origin is not list or len(args) != 1:
                raise WorkflowDefinitionError(
                    f"Positional collection for '{task_name}.{field_name}' requires "
                    f"a list[T] field, got {_type_name(field_annotation)}"
                )
            expected_type = args[0]
        else:
            if origin is not dict or len(args) != 2 or args[0] is not str:
                raise WorkflowDefinitionError(
                    f"Keyed collection for '{task_name}.{field_name}' requires "
                    f"a dict[str, T] field, got {_type_name(field_annotation)}"
                )
            expected_type = args[1]

        refs: list[OutputRef] = []
        modes: list[MemberMode] = []
        for member_label, ref, _mode in collection.labeled_members():
            produced_type = self._resolve_output_ref_type(ref)
            mode = self._collection_member_mode(produced_type, expected_type, keyed)
            if mode is None and ref.output_field is None and self.is_mapped_task(ref.task_name):
                root_type = produced_type.model_fields["root"].annotation
                mode = self._collection_member_mode(root_type, expected_type, keyed)
                if mode is not None:
                    ref = OutputRef(ref.task_name, "root")
            if mode is None:
                source = ref.task_name
                if ref.output_field is not None:
                    source += f".{ref.output_field}"
                spreadable = (
                    f"dict[str, {_type_name(expected_type)}]"
                    if keyed
                    else f"list[{_type_name(expected_type)}] or "
                    f"dict[str, {_type_name(expected_type)}]"
                )
                raise WorkflowDefinitionError(
                    f"Collection type mismatch for "
                    f"'{task_name}.{field_name}[{member_label}]': '{source}' produces "
                    f"{_type_name(produced_type)}, but collection element type is "
                    f"{_type_name(expected_type)} (members may also produce {spreadable})"
                )
            refs.append(ref)
            modes.append(mode)

        if keyed:
            return CollectionRef(
                "keyed",
                keyed_members=tuple(
                    (key, ref)
                    for (key, _old), ref in zip(collection.keyed_members, refs, strict=True)
                ),
                member_modes=tuple(modes),
            )
        return CollectionRef(
            "positional", positional_members=tuple(refs), member_modes=tuple(modes)
        )

    @staticmethod
    def _collection_member_mode(produced: Any, expected: Any, keyed: bool) -> MemberMode | None:
        """Return how a member producing *produced* joins a collection of *expected*.

        An exact element match wins, so ``list[dict[str, T]]`` fields still take
        dictionaries as items. ``None`` means the member is incompatible.
        """
        if produced is None or _is_type_compatible(produced, expected):
            return "item"
        origin = get_origin(produced)
        args = get_args(produced)
        if (
            not keyed
            and origin is list
            and len(args) == 1
            and _is_type_compatible(args[0], expected)
        ):
            return "list"
        if (
            origin is dict
            and len(args) == 2
            and args[0] is str
            and _is_type_compatible(args[1], expected)
        ):
            return "dict"
        return None

    def _validate_first_of(
        self,
        task_name: str,
        field_name: str,
        field_annotation: Any,
        alternatives: FirstOfRef,
    ) -> None:
        """Validate that every first_of member can fill the destination field."""
        for ref in alternatives.members:
            produced_type = self._resolve_output_ref_type(ref)
            if (
                field_annotation is not None
                and produced_type is not None
                and not _is_type_compatible(produced_type, field_annotation)
            ):
                source = ref.task_name
                if ref.output_field is not None:
                    source += f".{ref.output_field}"
                raise WorkflowDefinitionError(
                    f"first_of type mismatch for '{task_name}.{field_name}': '{source}' "
                    f"produces {_type_name(produced_type)}, but the field expects "
                    f"{_type_name(field_annotation)}"
                )

    def _validate_guards(self) -> None:
        """Validate guard sources and values, and switch branch coverage.

        Resolves a whole-output reference to a switch into its ``branch``
        field, normalizes guard values to the field's type (e.g. strings to
        enum members), and fills in the labels matched by ``otherwise()``.
        """
        for name, guard in list(self._guards.items()):
            source = guard.ref.task_name
            source_cls = self._tasks[source]
            if self.is_mapped_task(source):
                raise WorkflowDefinitionError(
                    f"Condition of task '{name}' cannot refer to mapped task '{source}'",
                    task_name=name,
                )
            switch = self.is_switch(source)
            field_name = guard.ref.output_field
            if field_name is None:
                if not switch:
                    raise WorkflowDefinitionError(
                        f"Condition of task '{name}' must refer to an output field of "
                        f"'{source}', which is not a switch task",
                        task_name=name,
                    )
                field_name = BRANCH_FIELD
            output_type = get_output_type(source_cls)
            if field_name not in output_type.model_fields:
                raise WorkflowDefinitionError(
                    f"Field '{field_name}' not found on {output_type.__name__} "
                    f"(output of {source}, used by the condition of '{name}')",
                    task_name=name,
                )
            annotation = output_type.model_fields[field_name].annotation
            is_branch = switch and field_name == BRANCH_FIELD
            values = guard.values
            if guard.op == "otherwise" and not is_branch:
                raise WorkflowDefinitionError(
                    f"otherwise() on task '{name}' requires a switch task, but "
                    f"'{source}' is not one",
                    task_name=name,
                )
            if guard.op == "in":
                values = tuple(
                    self._guard_value(name, source, field_name, annotation, value)
                    for value in values
                )
            elif guard.op in ("truthy", "falsy") and not _accepts_truthiness(annotation):
                raise WorkflowDefinitionError(
                    f"truthy/falsy condition of task '{name}' requires a bool or optional "
                    f"field, but {source}.{field_name} is {_type_name(annotation)}",
                    task_name=name,
                )
            self._guards[name] = Guard(OutputRef(source, field_name), guard.op, values)

        consumers: dict[str, list[str]] = {}
        for name, guard in self._guards.items():
            source = guard.ref.task_name
            if self.is_switch(source) and guard.ref.output_field == BRANCH_FIELD:
                consumers.setdefault(source, []).append(name)
        for switch_name, guarded in consumers.items():
            self._validate_switch_coverage(switch_name, guarded)

    def _validate_switch_coverage(self, switch_name: str, guarded: list[str]) -> None:
        """Every label of a switch needs a case; ``otherwise()`` must be reachable."""
        labels: tuple[Any, ...] = self._tasks[switch_name].branches  # type: ignore[attr-defined]
        claimed: list[Any] = []
        has_otherwise = False
        for name in guarded:
            guard = self._guards[name]
            if guard.op == "otherwise":
                has_otherwise = True
            elif guard.op == "in":
                claimed.extend(guard.values)
            else:
                claimed.extend(label for label in labels if bool(label) == (guard.op == "truthy"))
        unclaimed = tuple(label for label in labels if label not in claimed)
        readable = [plain_label(label) for label in unclaimed]
        if not has_otherwise:
            if unclaimed:
                raise WorkflowDefinitionError(
                    f"Switch '{switch_name}' has no task for branch(es) {readable}; "
                    "guard a task with on(...) or otherwise()",
                    task_name=switch_name,
                )
            return
        if not unclaimed:
            raise WorkflowDefinitionError(
                f"otherwise() on switch '{switch_name}' can never match: every branch "
                "already has a case",
                task_name=switch_name,
            )
        for name in guarded:
            guard = self._guards[name]
            if guard.op == "otherwise":
                self._guards[name] = Guard(guard.ref, "otherwise", unclaimed)

    @staticmethod
    def _guard_value(
        task_name: str, source: str, field_name: str, annotation: Any, value: Any
    ) -> Any:
        """Validate a guard value against the source field's annotation.

        Values are validated strictly, so ``"no"`` or ``1`` never silently become
        ``False``/``True``. A lax conversion is only accepted when it keeps the
        plain value, e.g. the YAML string ``"express"`` for an enum member.
        Dates and paths also accept their canonical string representation, so
        guards survive a JSON definition round trip without numeric or boolean
        coercion.
        """
        if annotation is None or annotation is Any:
            return value
        adapter: TypeAdapter[Any] = TypeAdapter(annotation)
        try:
            return adapter.validate_python(value, strict=True)
        except ValidationError:
            pass
        try:
            converted = adapter.validate_python(value)
        except ValidationError:
            converted = _MISSING_VALUE
        plain = plain_label(converted)
        if isinstance(value, str):
            if isinstance(plain, date):  # Includes datetime; mirrors JSON serialization.
                plain = plain.isoformat()
            elif isinstance(plain, PurePath):
                plain = str(plain)
        if converted is not _MISSING_VALUE and type(plain) is type(value) and plain == value:
            return converted
        raise WorkflowDefinitionError(
            f"Condition value {plain_label(value)!r} of task '{task_name}' is not a "
            f"valid value of {source}.{field_name} ({_type_name(annotation)})",
            task_name=task_name,
        )

    def _validate_result_task(self) -> None:
        """Ensure result_task is set and registered. Default to sole sink; raise if ambiguous."""
        if self._result_task_name is not None:
            if self._result_task_name not in self._tasks:
                raise WorkflowDefinitionError(
                    f"result_task '{self._result_task_name}' is not registered in "
                    f"workflow '{self.name}' (known tasks: {sorted(self._tasks)})"
                )
            return
        sinks = self._find_sinks()
        if len(sinks) == 1:
            self._result_task_name = sinks[0]
        else:
            raise WorkflowDefinitionError(
                f"Workflow '{self.name}' has {len(sinks)} sink tasks "
                f"({sinks}); specify result_task explicitly"
            )

    def as_task(
        self,
        *,
        name: str | None = None,
        display_name: str | None = None,
        job_configuration: JobConfiguration | None = None,
    ) -> type[Task[Any, Any]]:
        """Wrap this workflow as a task for composition in another workflow.

        The task input is inferred from the sole unconfigured root task and its
        output from this workflow's result task. If every root is configured,
        pass ``job_configuration`` and the generated task accepts ``EmptyConfig``.
        The task's ``display_name`` defaults to this workflow's ``display_name``.
        """
        from taskmaestro.workflow_task import workflow_task

        return workflow_task(
            self, name=name, display_name=display_name, job_configuration=job_configuration
        )

    def to_mermaid(self, *, job_configuration: JobConfiguration | None = None) -> str:
        """Return a Mermaid diagram string for this workflow."""
        from taskmaestro.visualization import to_mermaid

        return to_mermaid(self, job_configuration=job_configuration)

    def _find_sinks(self) -> list[str]:
        """Return task names with no downstream dependents."""
        has_dependents: set[str] = set()
        for name in self._dependencies:
            has_dependents.update(self._upstream_names(name))
        return [name for name in self._tasks if name not in has_dependents]


class WorkflowBuilder:
    """Fluent builder for DAG workflows."""

    def __init__(
        self,
        name: str,
        *,
        result_task: type[Task[Any, Any]] | str | None = None,
        display_name: str | None = None,
        description: str | None = None,
    ) -> None:
        check_display_name(display_name, f"workflow '{name}'")
        check_description(description, f"workflow '{name}'")
        self._workflow = Workflow.__new__(Workflow)
        self._workflow.name = name
        self._workflow.display_name = display_name
        self._workflow.description = description
        self._workflow._tasks = {}
        self._workflow._display_names = {}
        self._workflow._dependencies = {}
        self._workflow._config_fields = {}
        self._workflow._config_defaults = {}
        self._workflow._task_maps = {}
        self._workflow._guards = {}
        self._workflow._result_task_name = None
        # Store the raw result_task ref for resolution at build() time
        self._result_task_ref: type[Task[Any, Any]] | str | TaskHandle[Any] | None = result_task
        self._handle_owner = object()

    def _resolve_dep_name(self, dep_cls: type[Task[Any, Any]]) -> str:
        """Resolve a class reference to its registered name.

        Raises WorkflowDefinitionError if the class is not registered or
        is registered under multiple names (ambiguous).
        """
        wf = self._workflow
        matches = [name for name, cls in wf._tasks.items() if cls is dep_cls]
        if len(matches) == 1:
            return matches[0]
        if len(matches) == 0:
            raise WorkflowDefinitionError(
                f"Task class '{dep_cls.__name__}' not found in workflow. "
                f"Add it with add_task() before referencing it as a dependency."
            )
        raise WorkflowDefinitionError(
            f"Ambiguous reference to task class '{dep_cls.__name__}' — "
            f"it is registered under multiple names: {matches}. "
            f"Use a string name to disambiguate."
        )

    def _resolve_dep_ref(self, dep: TaskReference) -> str:
        """Resolve a class, name, or task handle to a registered name.

        String references are accepted as-is (validated at build time),
        allowing forward references to tasks not yet added.
        """
        if isinstance(dep, str):
            return dep
        if isinstance(dep, TaskHandle):
            self._validate_handle_owner(dep._owner)
            if dep.name not in self._workflow._tasks:
                raise WorkflowDefinitionError(
                    f"Task handle '{dep.name}' is not registered in this workflow"
                )
            return dep.name
        return self._resolve_dep_name(dep)

    def _validate_handle_owner(self, owner: object) -> None:
        if owner is not self._handle_owner:
            raise WorkflowDefinitionError("Task handle belongs to a different workflow builder")

    def _resolve_output_reference(self, ref: OutputReference) -> OutputRef:
        """Resolve a public task/output-field reference."""
        if isinstance(ref, OutputHandle):
            self._validate_handle_owner(ref._owner)
            return OutputRef(ref.task_name, ref.field_name)
        if isinstance(ref, tuple):
            task_ref, output_field = ref
            return OutputRef(self._resolve_dep_ref(task_ref), output_field)
        return OutputRef(self._resolve_dep_ref(ref))

    def _resolve_collection(self, collection: CollectionDependency) -> CollectionRef:
        """Resolve every task reference in a collection dependency."""
        if collection.kind == "positional":
            return CollectionRef(
                "positional",
                positional_members=tuple(
                    self._resolve_output_reference(ref) for ref in collection.positional_members
                ),
            )
        return CollectionRef(
            "keyed",
            keyed_members=tuple(
                (key, self._resolve_output_reference(ref)) for key, ref in collection.keyed_members
            ),
        )

    def add_task(
        self,
        task_cls: type[Task[Any, Any]],
        *,
        name: str | None = None,
        display_name: str | None = None,
        depends_on: (
            OutputReference
            | Mapping[str, OutputReference | CollectionDependency | FirstOfDependency]
            | None
        ) = None,
        config_fields: list[str] | None = None,
        config_defaults: Mapping[str, Any] | None = None,
        mapped_over: TaskMap | None = None,
        when: Condition | None = None,
    ) -> WorkflowBuilder:
        """Add a task to the DAG. Returns self for chaining.

        ``name`` optionally overrides the task class's default name,
        allowing the same class to appear multiple times with different names.
        ``display_name`` optionally overrides the class's human-readable label
        for this instance; it is never used to reference the task.

        ``depends_on`` accepts:
        - ``None`` — root task (no upstream)
        - ``TaskClass`` or ``TaskHandle`` — single upstream, whole output
        - ``"task_name"`` — single upstream by registered name
        - ``(task_reference, "field")`` or ``handle.field("field")`` — output field
        - ``{"field": task_reference, ...}`` — fan-in, whole outputs
        - ``{"field": output_reference, ...}`` — fan-in with field routing
        - ``{"field": collect(...), ...}`` — collect outputs into a list or dictionary
        - ``{"field": first_of(a, b), ...}`` — take whichever conditional branch ran

        ``config_defaults`` gives this instance default values for fields listed
        in ``config_fields``; a run-time ``JobConfiguration`` value overrides them.

        ``mapped_over`` expands this logical task over a configured mapping.

        ``when`` makes the task conditional, e.g. ``switch.on("label")``,
        ``switch.otherwise()``, ``condition.if_true()`` or
        ``when(handle.field("flag"), truthy=True)``. A task whose condition
        does not hold, or whose required upstream was skipped, is skipped.
        """
        wf = self._workflow
        task_name = name if name is not None else task_cls.name
        if task_name in wf._tasks:
            raise WorkflowDefinitionError(f"Duplicate task name '{task_name}'")
        check_display_name(display_name, f"task '{task_name}'")
        if isinstance(depends_on, FirstOfDependency):
            raise WorkflowDefinitionError(
                f"first_of() for task '{task_name}' must be assigned to a named input field"
            )
        if when is not None and not isinstance(when, Condition):
            raise WorkflowDefinitionError(
                f"when= for task '{task_name}' must be a condition such as "
                "switch.on(...) or when(...)"
            )
        wf._tasks[task_name] = task_cls
        if display_name is not None:
            wf._display_names[task_name] = display_name

        if depends_on is None:
            wf._dependencies[task_name] = None
        elif isinstance(depends_on, OutputHandle):
            resolved = self._resolve_output_reference(depends_on)
            wf._dependencies[task_name] = (
                resolved.task_name,
                cast(str, resolved.output_field),
            )
        elif isinstance(depends_on, tuple):
            dep_ref, field = depends_on
            resolved_name = self._resolve_dep_ref(dep_ref)
            wf._dependencies[task_name] = (resolved_name, field)
        elif isinstance(depends_on, Mapping):
            resolved_dependencies: dict[str, FanInValue] = {}
            for field, dep in depends_on.items():
                if isinstance(dep, CollectionDependency):
                    resolved_dependencies[field] = self._resolve_collection(dep)
                elif isinstance(dep, FirstOfDependency):
                    resolved_dependencies[field] = FirstOfRef(
                        tuple(self._resolve_output_reference(member) for member in dep.members)
                    )
                elif isinstance(dep, OutputHandle):
                    output_ref = self._resolve_output_reference(dep)
                    resolved_dependencies[field] = (
                        output_ref.task_name,
                        cast(str, output_ref.output_field),
                    )
                elif isinstance(dep, tuple):
                    dep_ref, dep_field = dep
                    resolved_name = self._resolve_dep_ref(dep_ref)
                    resolved_dependencies[field] = (resolved_name, dep_field)
                else:
                    resolved_dependencies[field] = self._resolve_dep_ref(dep)
            wf._dependencies[task_name] = resolved_dependencies
        else:
            resolved_name = self._resolve_dep_ref(depends_on)
            wf._dependencies[task_name] = resolved_name

        if config_fields is not None:
            wf._config_fields[task_name] = set(config_fields)
        if config_defaults:
            wf._config_defaults[task_name] = copy.deepcopy(dict(config_defaults))
        if mapped_over is not None:
            wf._task_maps[task_name] = mapped_over
        if when is not None:
            wf._guards[task_name] = Guard(
                self._resolve_output_reference(when.source), when.op, when.values
            )

        return self

    def task(
        self,
        task_cls: type[Task[Any, O]],
        *,
        name: str | None = None,
        display_name: str | None = None,
        depends_on: (
            OutputReference
            | Mapping[str, OutputReference | CollectionDependency | FirstOfDependency]
            | None
        ) = None,
        config_fields: list[str] | None = None,
        config_defaults: Mapping[str, Any] | None = None,
        mapped_over: TaskMap | None = None,
        when: Condition | None = None,
        **input_dependencies: OutputReference | CollectionDependency | FirstOfDependency,
    ) -> TaskHandle[O]:
        """Add a task and return an unambiguous handle to that instance.

        Unlike :meth:`add_task`, this method does not return the builder and is
        intended for local-variable-based graph construction. Named input
        dependencies may be passed directly as keyword arguments instead of
        through ``depends_on``.
        """
        if when is not None and not isinstance(when, Condition):
            # Before conditional execution existed, ``when=`` was an ordinary
            # keyword input dependency for a field named "when".
            input_dependencies = {**input_dependencies, "when": when}
            when = None
        if config_defaults is not None and not isinstance(config_defaults, Mapping):
            # ``config_defaults=`` was previously free for a field of that name.
            input_dependencies = {**input_dependencies, "config_defaults": config_defaults}
            config_defaults = None
        if input_dependencies:
            if depends_on is not None:
                raise WorkflowDefinitionError(
                    "Use either depends_on or keyword input dependencies, not both"
                )
            depends_on = input_dependencies
        self.add_task(
            task_cls,
            name=name,
            display_name=display_name,
            depends_on=depends_on,
            config_fields=config_fields,
            config_defaults=config_defaults,
            mapped_over=mapped_over,
            when=when,
        )
        task_name = name if name is not None else task_cls.name
        output_type = cast(type[BaseModel], self._workflow.get_output_annotation(task_name))
        return TaskHandle(task_name, output_type, self._handle_owner)

    def map_task(
        self,
        task_cls: type[Task[Any, O]],
        *,
        over: str,
        key_as: str,
        value_as: str,
        error_mode: Literal["fail_fast", "collect_all"] = "fail_fast",
        name: str | None = None,
        display_name: str | None = None,
        depends_on: (
            OutputReference
            | Mapping[str, OutputReference | CollectionDependency | FirstOfDependency]
            | None
        ) = None,
        config_fields: list[str] | None = None,
        config_defaults: Mapping[str, Any] | None = None,
        when: Condition | None = None,
        **input_dependencies: OutputReference | CollectionDependency | FirstOfDependency,
    ) -> TaskHandle[MappedOutput[O]]:
        """Add a task mapped over configured items and return its handle."""
        handle = self.task(
            task_cls,
            name=name,
            display_name=display_name,
            depends_on=depends_on,
            config_fields=config_fields,
            config_defaults=config_defaults,
            mapped_over=TaskMap(
                over=over,
                key_as=key_as,
                value_as=value_as,
                error_mode=error_mode,
            ),
            when=when,
            **input_dependencies,
        )
        return cast(TaskHandle[MappedOutput[O]], handle)

    def set_result_task(self, task: TaskReference) -> WorkflowBuilder:
        """Select the result task, accepting a class, name, or task handle."""
        self._result_task_ref = task
        return self

    def build(self) -> Workflow:
        """Finalize and validate the workflow.

        Returns an independent snapshot of the builder's current state: later
        calls on this builder never modify an already built workflow, and
        calling ``build()`` again yields a new, separately validated one.
        """
        source = self._workflow
        workflow = Workflow.__new__(Workflow)
        workflow.name = source.name
        workflow.display_name = source.display_name
        workflow.description = source.description
        workflow._tasks = dict(source._tasks)
        workflow._display_names = dict(source._display_names)
        # Fan-in dicts are copied because validation may rewrite their entries.
        workflow._dependencies = {
            name: dict(deps) if isinstance(deps, dict) else deps
            for name, deps in source._dependencies.items()
        }
        workflow._config_fields = {
            name: set(fields) for name, fields in source._config_fields.items()
        }
        workflow._config_defaults = copy.deepcopy(source._config_defaults)
        workflow._task_maps = dict(source._task_maps)
        workflow._guards = dict(source._guards)
        ref = self._result_task_ref
        workflow._result_task_name = self._resolve_dep_ref(ref) if ref is not None else None
        workflow._validate()
        return workflow
