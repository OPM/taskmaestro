"""Workflow definitions: an editable graph form of workflow YAML files.

A *definition* is a JSON-compatible document that describes a workflow as a
plain graph: task instances (``nodes``), connections between task outputs and
inputs (``edges``) and per-task configuration values (``inputs``). Editors
modify definitions; this module converts them from and to the standard
``workflow.yaml``/``input.yaml`` pair and from registered workflows.

Problems are reported as ``DefinitionError``.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from collections.abc import Callable
from itertools import pairwise
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError
from pydantic.json_schema import GenerateJsonSchema

from taskmaestro.discovery import registered_task_names
from taskmaestro.exceptions import ConfigLoadError, DefinitionError
from taskmaestro.introspection import (
    TaskSchemaGenerator,
    config_default_values,
    describe_workflow,
    describe_yaml_workflow,
    error_payload,
    jsonable,
    task_descriptor,
)
from taskmaestro.task import get_input_type
from taskmaestro.workflow import config_field_adapter
from taskmaestro.yaml_config import (
    import_class,
    load_workflow_only,
    resolve_task,
    workflow_imports,
    yaml_load,
)

SchemaGenerator = type[GenerateJsonSchema]
ValueFilter = Callable[[Any], Any]
DEFINITION_FORMAT = 1
WORKFLOW_FILE = "workflow.yaml"
INPUT_FILE = "input.yaml"
BACKUP_SUFFIX = ".bak"


# --- Small helpers ---


def _edge(
    upstream: str,
    output: str | None,
    downstream: str,
    input_field: str | None,
    *,
    collect: str | None = None,
    key: str | None = None,
) -> dict[str, Any]:
    edge: dict[str, Any] = {
        "from": upstream,
        "output": output,
        "to": downstream,
        "input": input_field,
    }
    if collect is not None:
        # A member of a collected input: "list" members keep their order, "dict" members a key
        edge["collect"] = collect
        edge["key"] = key
    return edge


def _map_json(task_map: Any) -> dict[str, Any]:
    return {
        "over": task_map.over,
        "key_as": task_map.key_as,
        "value_as": task_map.value_as,
        "error_mode": task_map.error_mode,
    }


def _empty_definition(
    name: str, display_name: str | None = None, description: str | None = None
) -> dict[str, Any]:
    return {
        "format": DEFINITION_FORMAT,
        "name": name,
        "display_name": display_name,
        "description": description,
        "result_task": None,
        "editable": True,
        "readonly_reasons": [],
        "warnings": [],
        "source": {"workflow_yaml": None, "input_yaml": None, "registered_id": None},
        "header_comment": "",
        "passthrough": {},
        "nodes": [],
        "edges": [],
        "inputs": {},
        "task_types": {},
        "task_type_errors": {},
        "describe": None,
        "describe_error": None,
    }


def header_comment(text: str) -> str:
    """Return the comment block at the top of a YAML file."""
    lines: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            lines.append(line.rstrip())
        elif stripped == "" and lines:
            lines.append("")
        elif stripped != "":
            break
    while lines and lines[-1] == "":
        lines.pop()
    return "\n".join(lines)


def _jsonable(value: Any, path: str) -> Any:
    try:
        return jsonable(value, path)
    except (TypeError, ValueError) as exc:
        raise DefinitionError(str(exc)) from exc


def _yaml_load(text: str, what: str) -> Any:
    try:
        return yaml_load(text)
    except yaml.YAMLError as exc:
        raise DefinitionError(f"{what} parse error: {exc}") from exc


def _is_identifier(name: Any) -> bool:
    return isinstance(name, str) and name.isidentifier()


def _is_display_name(display_name: Any) -> bool:
    return display_name is None or (isinstance(display_name, str) and bool(display_name.strip()))


# --- Loading YAML ---


class TaskResolver:
    """Resolve the ``task:`` strings of a YAML file like taskmaestro's loader."""

    def __init__(self) -> None:
        self.installed = registered_task_names()

    def resolve(self, task_id: str) -> type[Any]:
        try:
            return resolve_task(task_id, self.installed)
        except ConfigLoadError as exc:
            raise DefinitionError(str(exc)) from exc


def _inner_workflow_name(base_dir: Path, workflow_path: str) -> str:
    try:
        raw = yaml.safe_load((base_dir / workflow_path).read_text())
        return str(raw["workflow"]["name"])
    except Exception:
        return Path(workflow_path).stem


def _add_task_type(
    definition: dict[str, Any],
    task_id: str,
    cls: type[Any],
    schema_generator: SchemaGenerator,
) -> None:
    if task_id in definition["task_types"]:
        return
    try:
        definition["task_types"][task_id] = task_descriptor(task_id, cls, schema_generator)
    except Exception as exc:
        definition["readonly_reasons"].append(f"Cannot describe task '{task_id}': {exc}")


NESTED_TASK_PREFIX = "workflow:"
_NESTED_INPUT_SEPARATOR = "?input="
PYTHON_WORKFLOW_PREFIX = "python-workflow:"


def python_workflow_task_id(task_name: str) -> str:
    """Return the task id of a task that wraps a workflow built in Python.

    Such a wrapper (``as_task()``) has no YAML form. Its id is unique per task in
    the definition and only names its task type; it cannot be saved.
    """
    return f"{PYTHON_WORKFLOW_PREFIX}{task_name}"


def nested_task_id(workflow_path: str, workflow_input: str | None = None) -> str:
    """Return the task id of a nested ``workflow:`` entry.

    Nested entries have no ``task:`` string; definitions identify them by
    ``workflow:<path>`` (plus ``?input=<path>`` when the entry has a
    ``workflow_input``, which can change the wrapper's input type). Paths are as
    written in the YAML, relative to the outer workflow file.
    """
    task_id = f"{NESTED_TASK_PREFIX}{workflow_path}"
    if workflow_input:
        task_id += f"{_NESTED_INPUT_SEPARATOR}{workflow_input}"
    return task_id


def nested_task_type(
    base_dir: Path,
    workflow_path: str,
    workflow_input: str | None = None,
    *,
    schema_generator: SchemaGenerator = TaskSchemaGenerator,
    ancestors: tuple[Path, ...] = (),
) -> tuple[str, dict[str, Any]]:
    """Describe a nested workflow as a task type.

    Loads ``workflow_path`` (and ``workflow_input``) relative to ``base_dir``,
    wraps it like a YAML ``workflow:`` entry and returns
    ``(task_id, descriptor)``. ``ancestors`` holds the resolved paths of the
    enclosing workflow files, so a reference cycle is reported.

    Raises ``DefinitionError`` when the inner workflow cannot be loaded or
    wrapped (for example when it has no single input root).
    """
    task_id, _, descriptor = _nested_task(
        base_dir, workflow_path, workflow_input, schema_generator, ancestors
    )
    return task_id, descriptor


def _nested_task(
    base_dir: Path,
    workflow_path: str,
    workflow_input: str | None,
    schema_generator: SchemaGenerator,
    ancestors: tuple[Path, ...],
) -> tuple[str, frozenset[str], dict[str, Any]]:
    """Return ``(task_id, input field names, descriptor)`` of a nested workflow."""
    from taskmaestro.workflow_task import workflow_task

    task_id = nested_task_id(workflow_path, workflow_input)
    # ``base_dir`` may not exist yet: an outer workflow that has not been saved
    real_dir = Path(os.path.realpath(base_dir))
    inner_path = Path(os.path.abspath(real_dir / workflow_path))
    input_path = Path(os.path.abspath(real_dir / workflow_input)) if workflow_input else None
    try:
        with workflow_imports(inner_path.resolve().parent):
            inner, job_configuration = load_workflow_only(
                inner_path, input_path, _ancestors=ancestors
            )
            cls = workflow_task(inner, job_configuration=job_configuration)
            fields = frozenset(get_input_type(cls).model_fields)
            return task_id, fields, task_descriptor(task_id, cls, schema_generator)
    except Exception as exc:  # Errors raised by task modules at import time too.
        raise DefinitionError(f"Nested workflow '{workflow_path}': {exc}") from exc


def _warn_unknown_nested_inputs(
    definition: dict[str, Any], nested_inputs: dict[str, frozenset[str]]
) -> None:
    """Warn about values and connections for inputs a nested workflow does not have.

    The inputs of a nested task follow the inner workflow: renaming an inner
    task, or adding one with a field of the same name, renames them
    (``<task>_<field>``). The outer workflow then refers to an input that no
    longer exists and fails when it runs. The values are kept, so nothing is
    lost before the user picks the new input.
    """
    for node in definition["nodes"]:
        fields = nested_inputs.get(node["task"]) if node.get("workflow") else None
        if fields is None:
            continue
        name = node["name"]
        used = [(field, "has a value for") for field in node["config_fields"]]
        used += [
            (edge["input"], "connects")
            for edge in definition["edges"]
            if edge["to"] == name and edge["input"] is not None
        ]
        seen: set[str] = set()
        for field, action in used:
            if field in fields or field in seen:
                continue
            seen.add(field)
            renamed = sorted(f for f in fields if f.endswith(f"_{field}"))
            hint = (
                f"; it may have been renamed to {', '.join(map(repr, renamed))}" if renamed else ""
            )
            definition["warnings"].append(
                f"Task '{name}' {action} '{field}', which is not an input of the nested "
                f"workflow '{node['workflow']}'{hint}"
            )


def _load_nodes(
    definition: dict[str, Any],
    config: Any,
    workflow_path: Path,
    schema_generator: SchemaGenerator,
    nested_inputs: dict[str, frozenset[str]],
) -> dict[str, set[str]]:
    """Create one node per YAML entry and return the reference lookup.

    ``nested_inputs`` receives the input field names of each nested task type.
    """
    base_dir = workflow_path.parent
    resolver = TaskResolver()
    candidates: dict[str, set[str]] = {}
    for entry in config.workflow.tasks:
        node: dict[str, Any] = {
            "name": "",
            "display_name": entry.display_name,
            "task": entry.task,
            "config_fields": [],
        }
        if entry.workflow:
            key = entry.workflow
            name = entry.name or _inner_workflow_name(base_dir, entry.workflow)
            task_id = nested_task_id(entry.workflow, entry.workflow_input)
            node["task"] = task_id
            node["workflow"] = entry.workflow
            if entry.workflow_input:
                node["workflow_input"] = entry.workflow_input
            if (
                task_id not in definition["task_types"]
                and task_id not in definition["task_type_errors"]
            ):
                try:
                    _, fields, descriptor = _nested_task(
                        base_dir,
                        entry.workflow,
                        entry.workflow_input,
                        schema_generator,
                        (workflow_path.resolve(),),
                    )
                    definition["task_types"][task_id] = descriptor
                    nested_inputs[task_id] = fields
                except DefinitionError as exc:
                    # The node stays editable; validation reports the problem.
                    definition["task_type_errors"][task_id] = exc.message
        else:
            key = entry.task
            try:
                cls = resolver.resolve(entry.task)
            except DefinitionError as exc:
                cls = None
                definition["readonly_reasons"].append(
                    f"Cannot load task '{entry.task}': {exc.message}"
                )
            name = entry.name or (cls.name if cls is not None else entry.task)
            if cls is not None:
                _add_task_type(definition, entry.task, cls, schema_generator)
        if entry.map is not None:
            node["map"] = _map_json(entry.map)
        if any(existing["name"] == name for existing in definition["nodes"]):
            raise DefinitionError(f"Duplicate task name '{name}'", task=name)
        node["name"] = name
        node["config_fields"] = list(entry.config_fields or [])
        node["_declared_config"] = entry.config_fields is not None
        definition["nodes"].append(node)
        candidates.setdefault(key, set()).add(name)
        if entry.name:
            candidates.setdefault(entry.name, set()).add(name)
    return candidates


def _resolve_reference(candidates: dict[str, set[str]], ref: str, context: str) -> str:
    names = candidates.get(ref)
    where = f" for task '{context}'" if context else ""
    if names is None:
        raise DefinitionError(f"Dependency '{ref}'{where} not found", task=context or None)
    if len(names) > 1:
        raise DefinitionError(
            f"Dependency '{ref}'{where} is ambiguous; it matches {sorted(names)}. "
            "Use the instance name.",
            task=context or None,
        )
    return next(iter(names))


def _field_reference(raw: Any, task: str, field: str | None) -> tuple[str, str | None]:
    if isinstance(raw, str):
        return raw, None
    if isinstance(raw, list) and len(raw) == 2 and all(isinstance(item, str) for item in raw):
        return raw[0], raw[1]
    where = f" for field '{field}'" if field else ""
    raise DefinitionError(
        f"Invalid dependency {raw!r}{where} on task '{task}'", task=task, field=field
    )


def _load_edges(definition: dict[str, Any], config: Any, candidates: dict[str, set[str]]) -> None:
    entries = config.workflow.tasks
    nodes = definition["nodes"]
    linear = all(
        entry.depends_on is None and entry.map is None and entry.when is None for entry in entries
    )
    if linear:
        for previous, node in pairwise(nodes):
            definition["edges"].append(_edge(previous["name"], None, node["name"], None))
        if len(nodes) > 1:
            definition["warnings"].append(
                "The workflow has no 'depends_on' entries; tasks were chained in "
                "file order and the dependencies will be saved explicitly"
            )
        return

    for entry, node in zip(entries, nodes, strict=True):
        name = node["name"]
        if entry.when is not None:
            node["when"] = _load_when(entry.when, candidates, name)
        deps = entry.depends_on
        if deps is None:
            continue
        if isinstance(deps, dict):
            for field, raw in deps.items():
                if isinstance(raw, dict) and set(raw) == {"collect"}:
                    _load_collect(definition, candidates, raw["collect"], name, field)
                    continue
                if isinstance(raw, dict) and set(raw) == {"first_of"}:
                    _load_first_of(definition, candidates, raw["first_of"], name, field)
                    continue
                ref, output = _field_reference(raw, name, field)
                upstream = _resolve_reference(candidates, ref, name)
                definition["edges"].append(_edge(upstream, output, name, field))
            continue
        ref, output = _field_reference(deps, name, None)
        upstream = _resolve_reference(candidates, ref, name)
        definition["edges"].append(_edge(upstream, output, name, None))


def _load_when(when: Any, candidates: dict[str, set[str]], name: str) -> dict[str, Any]:
    """Return a node's ``when`` in YAML form, with task references resolved."""
    document = _jsonable(when.model_dump(by_alias=True, exclude_unset=True), name)
    if "switch" in document:
        document["switch"] = _resolve_reference(candidates, document["switch"], name)
    else:
        ref = document["ref"]
        if isinstance(ref, list):
            document["ref"] = [_resolve_reference(candidates, ref[0], name), ref[1]]
        else:
            document["ref"] = _resolve_reference(candidates, ref, name)
    return dict(document)


def _load_first_of(
    definition: dict[str, Any],
    candidates: dict[str, set[str]],
    members: Any,
    name: str,
    field: str,
) -> None:
    if not isinstance(members, list):
        raise DefinitionError(
            f"'first_of' for field '{field}' on task '{name}' must be a list",
            task=name,
            field=field,
        )
    for member in members:
        ref, output = _field_reference(member, name, field)
        upstream = _resolve_reference(candidates, ref, name)
        definition["edges"].append(
            _edge(upstream, output, name, field, collect="first_of", key=None)
        )


def _load_collect(
    definition: dict[str, Any],
    candidates: dict[str, set[str]],
    members: Any,
    name: str,
    field: str,
) -> None:
    if isinstance(members, list):
        keyed: list[tuple[str | None, Any]] = [(None, member) for member in members]
        kind = "list"
    elif isinstance(members, dict):
        keyed = [(str(key), member) for key, member in members.items()]
        kind = "dict"
    else:
        raise DefinitionError(
            f"'collect' for field '{field}' on task '{name}' must be a list or mapping",
            task=name,
            field=field,
        )
    for key, member in keyed:
        ref, output = _field_reference(member, name, field)
        upstream = _resolve_reference(candidates, ref, name)
        definition["edges"].append(_edge(upstream, output, name, field, collect=kind, key=key))


def _load_inputs(definition: dict[str, Any], input_path: Path | None) -> None:
    raw_input: Any = {}
    if input_path is not None and input_path.exists():
        raw_input = _yaml_load(input_path.read_text(), "Input YAML") or {}
    if not isinstance(raw_input, dict):
        raise DefinitionError("Input YAML file must contain a mapping")

    nodes = {node["name"]: node for node in definition["nodes"]}
    for key, values in raw_input.items():
        if key not in nodes:
            definition["warnings"].append(f"Dropped input values for unknown task '{key}'")
            continue
        if values is None:
            values = {}
        if not isinstance(values, dict):
            raise DefinitionError(f"Input value for task '{key}' must be a mapping", task=key)
        definition["inputs"][key] = _jsonable(values, str(key))

    for node in nodes.values():
        values = definition["inputs"].setdefault(node["name"], {})
        map_source = node.get("map", {}).get("over") if node.get("map") else None
        if not node.pop("_declared_config"):
            # taskmaestro uses the input keys when config_fields is omitted.
            node["config_fields"] = [field for field in values if field != map_source]
        wired = {
            edge["input"]
            for edge in definition["edges"]
            if edge["to"] == node["name"] and edge["input"] is not None
        }
        for field in sorted(wired & set(node["config_fields"])):
            node["config_fields"].remove(field)
            if field in values:
                definition["warnings"].append(
                    f"Input '{node['name']}.{field}' is connected to an upstream task; "
                    "its configured value was dropped"
                )
                del values[field]
        if definition["editable"]:
            for field in [f for f in values if f not in node["config_fields"]]:
                if field == map_source:
                    continue
                definition["warnings"].append(
                    f"Dropped value for '{node['name']}.{field}', which is not a "
                    "configuration field"
                )
                del values[field]
    definition["inputs"] = {name: definition["inputs"][name] for name in nodes}


def describe_yaml(
    workflow_path: Path,
    input_path: Path | None = None,
    schema_generator: SchemaGenerator = TaskSchemaGenerator,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Describe a YAML workflow. Returns ``(description, error)``."""
    try:
        return describe_yaml_workflow(workflow_path, input_path, schema_generator), None
    except Exception as exc:  # Errors raised by task modules at import time too.
        return None, error_payload("configuration_error", exc, str(exc))


def load_definition(
    workflow_dir: Path,
    *,
    describe: bool = False,
    schema_generator: SchemaGenerator = TaskSchemaGenerator,
) -> dict[str, Any]:
    """Load ``workflow.yaml`` (and ``input.yaml``) from a workflow folder.

    ``schema_generator`` produces the JSON schemas of task inputs and outputs.
    """
    from pydantic import ValidationError

    from taskmaestro.yaml_config import YamlWorkflowConfig

    workflow_dir = workflow_dir.resolve()
    workflow_path = workflow_dir / WORKFLOW_FILE
    input_path = workflow_dir / INPUT_FILE
    try:
        text = workflow_path.read_text()
    except OSError as exc:
        raise DefinitionError(f"Cannot read '{workflow_path}': {exc}") from exc
    raw = _yaml_load(text, "YAML")
    if not isinstance(raw, dict):
        raise DefinitionError("YAML file must contain a mapping at top level")
    try:
        config = YamlWorkflowConfig.model_validate(raw)
    except ValidationError as exc:
        raise DefinitionError(f"YAML schema validation error: {exc}") from exc

    definition = _empty_definition(
        config.workflow.name, config.workflow.display_name, config.workflow.description
    )
    definition["source"] = {
        "workflow_yaml": str(workflow_path),
        "input_yaml": str(input_path) if input_path.exists() else None,
        "registered_id": None,
    }
    definition["header_comment"] = header_comment(text)
    definition["passthrough"] = {
        key: _jsonable(value, str(key)) for key, value in raw.items() if key != "workflow"
    }

    with workflow_imports(workflow_dir):
        nested_inputs: dict[str, frozenset[str]] = {}
        candidates = _load_nodes(
            definition, config, workflow_path, schema_generator, nested_inputs
        )
        _load_edges(definition, config, candidates)
        if config.workflow.result_task:
            definition["result_task"] = _resolve_reference(
                candidates, config.workflow.result_task, ""
            )
        definition["editable"] = not definition["readonly_reasons"]
        _load_inputs(definition, input_path)
        _warn_unknown_nested_inputs(definition, nested_inputs)

        if describe:
            definition["describe"], definition["describe_error"] = describe_yaml(
                workflow_path,
                input_path if input_path.exists() else None,
                schema_generator,
            )
    return definition


# --- Registered workflows ---


def _class_task_id(cls: type[Any], class_ids: dict[type[Any], str]) -> str | None:
    """Return a task identifier that resolves back to ``cls``, if any."""
    if cls in class_ids:
        return class_ids[cls]
    if "<locals>" in cls.__qualname__:
        return None
    path = f"{cls.__module__}.{cls.__qualname__}"
    try:
        return path if import_class(path) is cls else None
    except ConfigLoadError:
        return None


def _exported_defaults(workflow: Any, name: str, cls: Any) -> dict[str, Any]:
    """Return a task's config defaults as input values that reload unchanged.

    Each exported value is read back through its input field type and must give
    the original value; otherwise saving and reloading the definition would
    silently change the workflow (e.g. masked secrets, ``Json`` fields).
    """
    try:
        exported = config_default_values(workflow, name)
    except (TypeError, ValueError) as exc:
        raise DefinitionError(str(exc), task=name) from exc
    input_type = get_input_type(cls)
    for field, value in workflow.get_config_defaults(name).items():
        adapter = config_field_adapter(input_type, field)
        try:
            reloaded = adapter.validate_python((exported[field],))
        except ValidationError as exc:
            raise DefinitionError(
                f"Config default '{name}.{field}' does not reload from its export: {exc}",
                task=name,
                field=field,
            ) from exc
        if reloaded != adapter.validate_python((value,)):
            raise DefinitionError(
                f"Config default '{name}.{field}' reloads from its export to a different value",
                task=name,
                field=field,
            )
    return exported


def _add_python_workflow(
    definition: dict[str, Any],
    node: dict[str, Any],
    cls: type[Any],
    schema_generator: SchemaGenerator,
) -> None:
    """Describe a task that wraps a workflow built in Python (``as_task()``).

    The inner workflow has no file a YAML ``workflow:`` entry can refer to, so
    the definition stays read-only. The node still gets a task id and a task
    type, so the wrapper can be shown with its inputs and outputs.
    """
    name = node["name"]
    inner_name = cls._inner_workflow.name
    task_id = python_workflow_task_id(name)
    node["task"] = task_id
    node["python_workflow"] = inner_name
    _add_task_type(definition, task_id, cls, schema_generator)
    definition["readonly_reasons"].append(
        f"Task '{name}' runs the workflow '{inner_name}', which is built in Python "
        "(as_task() or workflow_task()); only nested workflows from a YAML file "
        "can be saved"
    )


def definition_from_workflow(
    workflow: Any,
    registered_id: str | None,
    class_ids: dict[type[Any], str],
    *,
    describe: bool = False,
    schema_generator: SchemaGenerator = TaskSchemaGenerator,
) -> dict[str, Any]:
    """Convert an in-memory workflow to a definition.

    ``class_ids`` maps registered task classes to their entry-point names.
    """
    from taskmaestro.dependencies import CollectionRef, FirstOfRef

    definition = _empty_definition(workflow.name, workflow.display_name, workflow.description)
    definition["source"]["registered_id"] = registered_id
    reasons = definition["readonly_reasons"]

    has_dependents: set[str] = set()
    for name, cls in workflow.topological_order():
        node: dict[str, Any] = {
            "name": name,
            "display_name": workflow.instance_display_name(name),
            "task": None,
            "config_fields": sorted(workflow.get_config_fields(name)),
        }
        if hasattr(cls, "_inner_workflow"):
            _add_python_workflow(definition, node, cls, schema_generator)
        else:
            task_id = _class_task_id(cls, class_ids)
            if task_id is None:
                reasons.append(
                    f"Task '{name}' uses class '{cls.__module__}.{cls.__qualname__}', "
                    "which cannot be referenced from YAML"
                )
            else:
                node["task"] = task_id
                _add_task_type(definition, task_id, cls, schema_generator)
        task_map = workflow.get_task_map(name)
        if task_map is not None:
            node["map"] = _map_json(task_map)
        guard = workflow.get_guard(name)
        if guard is not None:
            node["when"] = _guard_document(workflow, guard)
            has_dependents.add(guard.ref.task_name)
        definition["nodes"].append(node)
        # Config defaults become ordinary input values of the task.
        definition["inputs"][name] = _exported_defaults(workflow, name, cls)

        deps = workflow.get_dependencies(name)
        if deps is None:
            continue
        if isinstance(deps, str):
            definition["edges"].append(_edge(deps, None, name, None))
        elif isinstance(deps, tuple):
            definition["edges"].append(_edge(deps[0], deps[1], name, None))
        else:
            for field, ref in deps.items():
                if isinstance(ref, CollectionRef):
                    kind = "list" if ref.kind == "positional" else "dict"
                    members = (
                        [(None, member) for member in ref.positional_members]
                        if ref.kind == "positional"
                        else list(ref.keyed_members)
                    )
                    for key, member in members:
                        definition["edges"].append(
                            _edge(
                                member.task_name,
                                member.output_field,
                                name,
                                field,
                                collect=kind,
                                key=key,
                            )
                        )
                elif isinstance(ref, FirstOfRef):
                    for member in ref.members:
                        definition["edges"].append(
                            _edge(
                                member.task_name,
                                member.output_field,
                                name,
                                field,
                                collect="first_of",
                                key=None,
                            )
                        )
                elif isinstance(ref, tuple):
                    definition["edges"].append(_edge(ref[0], ref[1], name, field))
                else:
                    definition["edges"].append(_edge(ref, None, name, field))

    has_dependents.update(edge["from"] for edge in definition["edges"])
    sinks = [node["name"] for node in definition["nodes"] if node["name"] not in has_dependents]
    if sinks != [workflow.result_task_name]:
        definition["result_task"] = workflow.result_task_name
    definition["editable"] = not reasons
    if describe:
        try:
            definition["describe"] = describe_workflow(workflow, schema_generator=schema_generator)
        except Exception as exc:
            definition["describe_error"] = {
                "code": "describe_error",
                "message": str(exc),
            }
    return definition


def _guard_document(workflow: Any, guard: Any) -> dict[str, Any]:
    """Return the YAML form of a resolved guard."""
    from taskmaestro.conditions import BRANCH_FIELD, plain_label

    source = guard.ref.task_name
    values = [
        _jsonable(plain_label(value), f"{source}.{guard.ref.output_field}")
        for value in guard.values
    ]
    if workflow.is_switch(source) and guard.ref.output_field == BRANCH_FIELD:
        if guard.op == "otherwise":
            return {"switch": source, "otherwise": True}
        if guard.op == "in":
            return {"switch": source, "case": values[0] if len(values) == 1 else values}
    document: dict[str, Any] = {"ref": [source, guard.ref.output_field]}
    if guard.op in ("truthy", "falsy"):
        document["truthy"] = guard.op == "truthy"
    elif len(values) == 1:
        document["equals"] = values[0]
    else:
        document["in"] = values
    return document


# --- Saving YAML ---


class _FlowList(list[Any]):
    """A list written in YAML flow style (``[a, b]``)."""


class _Dumper(yaml.SafeDumper):
    def increase_indent(self, flow: bool = False, indentless: bool = False) -> Any:
        return super().increase_indent(flow, False)


def _represent_flow_list(dumper: yaml.SafeDumper, data: _FlowList) -> Any:
    return dumper.represent_sequence("tag:yaml.org,2002:seq", data, flow_style=True)


_Dumper.add_representer(_FlowList, _represent_flow_list)


def _dump_yaml(data: Any) -> str:
    return yaml.dump(
        data,
        Dumper=_Dumper,
        sort_keys=False,
        default_flow_style=False,
        allow_unicode=True,
        width=100,
    )


def _reference(upstream: str, output: str | None) -> Any:
    return upstream if output is None else _FlowList([upstream, output])


def _check_saveable(definition: dict[str, Any]) -> None:
    if not definition.get("editable", True):
        reasons = "; ".join(definition.get("readonly_reasons", []))
        raise DefinitionError(f"The workflow is read-only and cannot be saved: {reasons}")
    if not _is_identifier(definition.get("name", "")):
        raise DefinitionError(f"Invalid workflow name '{definition.get('name', '')}'")
    if not _is_display_name(definition.get("display_name")):
        raise DefinitionError(f"Invalid workflow display name {definition.get('display_name')!r}")
    if not _is_display_name(definition.get("description")):
        raise DefinitionError(f"Invalid workflow description {definition.get('description')!r}")
    nodes = definition.get("nodes", [])
    if not nodes:
        raise DefinitionError("The workflow has no tasks")
    names: set[str] = set()
    for node in nodes:
        name = node.get("name")
        if not _is_identifier(name):
            raise DefinitionError(f"Invalid task name '{name}'", task=name)
        if name in names:
            raise DefinitionError(f"Duplicate task name '{name}'", task=name)
        if not _is_display_name(node.get("display_name")):
            raise DefinitionError(
                f"Invalid display name {node.get('display_name')!r} for task '{name}'", task=name
            )
        if node.get("workflow") is not None:
            if not isinstance(node["workflow"], str) or not node["workflow"]:
                raise DefinitionError(f"Task '{name}' has an invalid nested workflow", task=name)
            workflow_input = node.get("workflow_input")
            if workflow_input is not None and not isinstance(workflow_input, str):
                raise DefinitionError(f"Task '{name}' has an invalid workflow input", task=name)
        elif not node.get("task"):
            raise DefinitionError(f"Task '{name}' has no task type", task=name)
        elif node.get("python_workflow") is not None or str(node["task"]).startswith(
            PYTHON_WORKFLOW_PREFIX
        ):
            raise DefinitionError(
                f"Task '{name}' runs a workflow built in Python, which cannot be saved",
                task=name,
            )
        names.add(name)
    for edge in definition.get("edges", []):
        for end in ("from", "to"):
            if edge.get(end) not in names:
                raise DefinitionError(f"Connection refers to unknown task '{edge.get(end)}'")
    for node in nodes:
        when = node.get("when")
        if when is None:
            continue
        if not isinstance(when, dict):
            raise DefinitionError(
                f"Invalid condition for task '{node['name']}'", task=node["name"]
            )
        source = when.get("switch", when.get("ref"))
        if not source:
            raise DefinitionError(
                f"Condition of task '{node['name']}' needs 'switch' or 'ref'",
                task=node["name"],
            )
        if isinstance(source, list) and source:
            source = source[0]
        if source not in names:
            raise DefinitionError(
                f"Condition of task '{node['name']}' refers to unknown task '{source}'",
                task=node["name"],
            )
    result_task = definition.get("result_task")
    if result_task is not None and result_task not in names:
        raise DefinitionError(f"Unknown result task '{result_task}'")


def _dependencies(definition: dict[str, Any], node_name: str) -> Any:
    incoming = [edge for edge in definition.get("edges", []) if edge["to"] == node_name]
    whole = [edge for edge in incoming if edge.get("input") is None]
    fields = [edge for edge in incoming if edge.get("input") is not None]
    if whole and fields:
        raise DefinitionError(
            f"Task '{node_name}' cannot take its whole input from one task and "
            "individual input fields from others",
            task=node_name,
        )
    if len(whole) > 1:
        raise DefinitionError(
            f"Task '{node_name}' has more than one connection to its whole input",
            task=node_name,
        )
    if whole:
        return _reference(whole[0]["from"], whole[0].get("output"))
    if not fields:
        return None
    deps: dict[str, Any] = {}
    for edge in fields:
        if edge.get("collect"):
            _add_collect_member(deps, edge, node_name)
            continue
        if edge["input"] in deps:
            raise DefinitionError(
                f"Input '{node_name}.{edge['input']}' has more than one connection",
                task=node_name,
                field=edge["input"],
            )
        deps[edge["input"]] = _reference(edge["from"], edge.get("output"))
    return deps


def _add_collect_member(deps: dict[str, Any], edge: dict[str, Any], node_name: str) -> None:
    field = edge["input"]
    kind = edge["collect"]
    if kind == "first_of":
        _add_first_of_member(deps, edge, node_name)
        return
    if kind not in ("list", "dict"):
        raise DefinitionError(
            f"Unknown collect kind '{kind}' for input '{node_name}.{field}'",
            task=node_name,
            field=field,
        )
    existing = deps.get(field)
    if existing is None:
        existing = {"collect": [] if kind == "list" else {}}
        deps[field] = existing
    found = existing.get("collect") if isinstance(existing, dict) else None
    if not isinstance(found, list if kind == "list" else dict):
        raise DefinitionError(
            f"Input '{node_name}.{field}' mixes collected and direct connections, "
            "or list and keyed members",
            task=node_name,
            field=field,
        )
    members: Any = found
    reference = _reference(edge["from"], edge.get("output"))
    if kind == "list":
        members.append(reference)
        return
    key = edge.get("key")
    if not isinstance(key, str) or not key:
        raise DefinitionError(
            f"A keyed member of '{node_name}.{field}' has no key",
            task=node_name,
            field=field,
        )
    if key in members:
        raise DefinitionError(
            f"Duplicate key '{key}' in '{node_name}.{field}'",
            task=node_name,
            field=field,
        )
    members[key] = reference


def _add_first_of_member(deps: dict[str, Any], edge: dict[str, Any], node_name: str) -> None:
    field = edge["input"]
    existing = deps.setdefault(field, {"first_of": []})
    found = existing.get("first_of") if isinstance(existing, dict) else None
    if not isinstance(found, list):
        raise DefinitionError(
            f"Input '{node_name}.{field}' mixes first_of alternatives with other connections",
            task=node_name,
            field=field,
        )
    found.append(_reference(edge["from"], edge.get("output")))


def _map_document(task_map: Any, node_name: str) -> dict[str, Any]:
    if not isinstance(task_map, dict):
        raise DefinitionError(f"Invalid map for task '{node_name}'", task=node_name)
    document: dict[str, Any] = {}
    for key in ("over", "key_as", "value_as"):
        value = task_map.get(key)
        if not _is_identifier(value):
            raise DefinitionError(
                f"Invalid map '{key}' for task '{node_name}': {value!r}", task=node_name
            )
        document[key] = value
    if document["key_as"] == document["value_as"]:
        raise DefinitionError(
            f"The map of task '{node_name}' uses '{document['key_as']}' for both the key "
            "and the value",
            task=node_name,
        )
    error_mode = task_map.get("error_mode") or "fail_fast"
    if error_mode not in ("fail_fast", "collect_all"):
        raise DefinitionError(
            f"Invalid map error mode '{error_mode}' for task '{node_name}'",
            task=node_name,
        )
    if error_mode != "fail_fast":
        document["error_mode"] = error_mode
    return document


def _when_document(when: dict[str, Any]) -> dict[str, Any]:
    document = dict(when)
    if isinstance(document.get("ref"), list):
        document["ref"] = _FlowList(document["ref"])
    if isinstance(document.get("case"), list):
        document["case"] = _FlowList(document["case"])
    if isinstance(document.get("in"), list):
        document["in"] = _FlowList(document["in"])
    return document


def workflow_document(definition: dict[str, Any]) -> dict[str, Any]:
    """Build the ``workflow.yaml`` document for a definition."""
    _check_saveable(definition)
    nodes = definition["nodes"]
    has_edges = bool(definition.get("edges"))
    tasks: list[dict[str, Any]] = []
    for index, node in enumerate(nodes):
        entry: dict[str, Any]
        if node.get("workflow") is not None:
            entry = {"workflow": node["workflow"]}
            if node.get("workflow_input"):
                entry["workflow_input"] = node["workflow_input"]
            entry["name"] = node["name"]
        else:
            entry = {"task": node["task"], "name": node["name"]}
        if node.get("display_name"):
            entry["display_name"] = node["display_name"]
        deps = _dependencies(definition, node["name"])
        if deps is None and index == 0 and len(nodes) > 1 and not has_edges:
            # Without any depends_on taskmaestro chains the tasks in file order.
            deps = {}
        if deps is not None:
            entry["depends_on"] = deps
        if node.get("config_fields"):
            entry["config_fields"] = _FlowList(node["config_fields"])
        if node.get("map"):
            entry["map"] = _map_document(node["map"], node["name"])
        if node.get("when"):
            entry["when"] = _when_document(node["when"])
        tasks.append(entry)

    section: dict[str, Any] = {"name": definition["name"]}
    if definition.get("display_name"):
        section["display_name"] = definition["display_name"]
    if definition.get("description"):
        section["description"] = definition["description"]
    if definition.get("result_task"):
        section["result_task"] = definition["result_task"]
    section["tasks"] = tasks
    document: dict[str, Any] = {"workflow": section}
    for key, value in (definition.get("passthrough") or {}).items():
        if key != "workflow":
            document[key] = value
    return document


def input_document(
    definition: dict[str, Any], value_filter: ValueFilter | None = None
) -> dict[str, Any]:
    """Build the ``input.yaml`` document: one key per task, literal values only.

    ``value_filter`` is applied to each task's values, e.g. to drop values that
    must not be persisted.
    """
    inputs = definition.get("inputs") or {}
    document: dict[str, Any] = {}
    for node in definition["nodes"]:
        values = inputs.get(node["name"]) or {}
        fields = list(node.get("config_fields") or [])
        if node.get("map"):
            fields.append(node["map"].get("over"))
        kept = {field: value for field, value in values.items() if field in fields}
        document[node["name"]] = value_filter(kept) if value_filter is not None else kept
    return document


def _write_atomically(path: Path, text: str) -> None:
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(temp_name, path)
    except BaseException:
        Path(temp_name).unlink(missing_ok=True)
        raise


def _rebased_path(path: str, source_dir: Path, out_dir: Path) -> str:
    if Path(path).is_absolute():
        return path
    # A folder may be a symlink, and `..` in the YAML goes to the parent of its target
    target = os.path.abspath(Path(os.path.realpath(source_dir)) / path)
    try:
        return Path(os.path.relpath(target, os.path.realpath(out_dir))).as_posix()
    except ValueError:  # Different drives on Windows.
        return Path(target).as_posix()


def rebase_nested_paths(
    definition: dict[str, Any], source_dir: Path, out_dir: Path
) -> dict[str, Any]:
    """Return a copy of ``definition`` with nested paths relative to ``out_dir``.

    ``workflow:`` and ``workflow_input:`` paths are relative to the folder of
    the workflow file; this rewrites them for a file saved in another folder.
    Task ids and task type keys of nested nodes follow the new paths.
    """
    rebased = dict(definition)
    rebased["nodes"] = []
    task_types = dict(definition.get("task_types") or {})
    errors = dict(definition.get("task_type_errors") or {})
    for node in definition.get("nodes", []):
        if node.get("workflow") is None:
            rebased["nodes"].append(node)
            continue
        node = dict(node)
        old_id = node.get("task")
        node["workflow"] = _rebased_path(node["workflow"], source_dir, out_dir)
        if node.get("workflow_input"):
            node["workflow_input"] = _rebased_path(node["workflow_input"], source_dir, out_dir)
        node["task"] = nested_task_id(node["workflow"], node.get("workflow_input"))
        if old_id in task_types:
            task_types.setdefault(node["task"], {**task_types[old_id], "id": node["task"]})
        if old_id in errors:
            errors.setdefault(node["task"], errors[old_id])
        rebased["nodes"].append(node)
    rebased["task_types"] = task_types
    rebased["task_type_errors"] = errors
    return rebased


def _check_nested_files(definition: dict[str, Any], out_dir: Path) -> None:
    real_dir = Path(os.path.realpath(out_dir))
    for node in definition["nodes"]:
        for key in ("workflow", "workflow_input"):
            path = node.get(key)
            if path and not Path(os.path.abspath(real_dir / path)).is_file():
                raise DefinitionError(
                    f"Nested workflow file '{path}' of task '{node['name']}' does not exist",
                    task=node["name"],
                )


def write_definition(
    definition: dict[str, Any],
    out_dir: Path,
    *,
    workflow_only: bool = False,
    backup: bool = False,
    value_filter: ValueFilter | None = None,
    source_dir: Path | None = None,
) -> dict[str, Any]:
    """Write ``workflow.yaml`` (and ``input.yaml``) for a definition.

    ``source_dir`` is the folder the definition's nested ``workflow:`` paths are
    relative to; they are rebased to ``out_dir``. Without it they are written as
    they are. The result lists the written nested paths per task in
    ``nested``.
    """
    # Before the nested paths are used, which must be strings
    _check_saveable(definition)
    if source_dir is not None:
        definition = rebase_nested_paths(definition, source_dir, out_dir)
    _check_nested_files(definition, out_dir)
    workflow_text = "\n".join(
        _dump_yaml({key: value}) for key, value in workflow_document(definition).items()
    )
    comment = (definition.get("header_comment") or "").strip("\n")
    if comment:
        workflow_text = f"{comment}\n\n{workflow_text}"
    input_text = None if workflow_only else _dump_yaml(input_document(definition, value_filter))

    out_dir.mkdir(parents=True, exist_ok=True)
    workflow_path = out_dir / WORKFLOW_FILE
    input_path = out_dir / INPUT_FILE
    backups: list[str] = []
    if backup:
        for path in (workflow_path, input_path):
            backup_path = path.with_name(path.name + BACKUP_SUFFIX)
            if path.exists() and not backup_path.exists():
                shutil.copy2(path, backup_path)
                backups.append(str(backup_path))

    _write_atomically(workflow_path, workflow_text)
    if input_text is not None:
        _write_atomically(input_path, input_text)
    return {
        "status": "ok",
        "workflow_yaml": str(workflow_path),
        "input_yaml": str(input_path) if input_text is not None else None,
        "backups": backups,
        "nested": {
            node["name"]: {
                "task": node["task"],
                "workflow": node["workflow"],
                "workflow_input": node.get("workflow_input"),
            }
            for node in definition["nodes"]
            if node.get("workflow") is not None
        },
    }
