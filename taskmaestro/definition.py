"""Workflow definitions: an editable graph form of workflow YAML files.

A *definition* is a JSON-compatible document that describes a workflow as a
plain graph: task instances (``nodes``), connections between task outputs and
inputs (``edges``) and per-task configuration values (``inputs``). Editors
modify definitions; this module converts them from and to the standard
``workflow.yaml``/``input.yaml`` pair and from registered workflows.

Problems are reported as ``DefinitionError``.
"""

from __future__ import annotations

import copy
import os
import shutil
import tempfile
from collections.abc import Callable
from itertools import pairwise
from pathlib import Path
from typing import Any, cast

import yaml
from pydantic import PydanticSchemaGenerationError, TypeAdapter
from pydantic.json_schema import GenerateJsonSchema

from taskmaestro.discovery import registered_task_names
from taskmaestro.exceptions import ConfigLoadError, DefinitionError, WorkflowDefinitionError
from taskmaestro.introspection import (
    TaskSchemaGenerator,
    describe_workflow,
    describe_yaml_workflow,
    error_payload,
    jsonable,
    task_descriptor,
)
from taskmaestro.task import get_input_type
from taskmaestro.yaml_config import import_class, resolve_task, workflow_imports, yaml_load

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
    edge = {"from": upstream, "output": output, "to": downstream, "input": input_field}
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


def _empty_definition(name: str) -> dict[str, Any]:
    return {
        "format": DEFINITION_FORMAT,
        "name": name,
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


def _load_nodes(
    definition: dict[str, Any], config: Any, base_dir: Path, schema_generator: SchemaGenerator
) -> dict[str, set[str]]:
    """Create one node per YAML entry and return the reference lookup."""
    resolver = TaskResolver()
    candidates: dict[str, set[str]] = {}
    for entry in config.workflow.tasks:
        node: dict[str, Any] = {"name": "", "task": entry.task, "config_fields": []}
        if entry.workflow:
            key = entry.workflow
            name = entry.name or _inner_workflow_name(base_dir, entry.workflow)
            node["workflow"] = entry.workflow
            definition["readonly_reasons"].append(
                f"Task '{name}' is a nested workflow ('{entry.workflow}')"
            )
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

    definition = _empty_definition(config.workflow.name)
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
        candidates = _load_nodes(definition, config, workflow_dir, schema_generator)
        _load_edges(definition, config, candidates)
        if config.workflow.result_task:
            definition["result_task"] = _resolve_reference(
                candidates, config.workflow.result_task, ""
            )
        definition["editable"] = not definition["readonly_reasons"]
        _load_inputs(definition, input_path)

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


def _check_lossless(input_type: Any, defaults: dict[str, Any], exported: dict[str, Any]) -> None:
    """Raise if reloading the export gives different values for the defaulted fields.

    Compares through the whole input model when the defaults alone can build it,
    otherwise field by field through the field types.
    """
    try:
        original = input_type.model_validate(copy.deepcopy(defaults))
    except Exception:
        original = None
    if original is not None:
        try:
            reloaded = input_type.model_validate(copy.deepcopy(exported))
        except Exception as exc:
            raise WorkflowDefinitionError(f"the export does not reload: {exc!r}") from exc
        changed = [key for key in defaults if getattr(original, key) != getattr(reloaded, key)]
    else:
        changed = []
        for key, value in defaults.items():
            adapter: TypeAdapter[Any] = TypeAdapter(
                tuple[input_type.model_fields[key].rebuild_annotation()],  # type: ignore[misc, arg-type]
                config=input_type.model_config,
            )
            try:
                before = adapter.validate_python((copy.deepcopy(value),))
            except ValueError:
                continue  # needs model validators: cannot be compared on its own
            try:
                after = adapter.validate_python((copy.deepcopy(exported[key]),))
            except Exception as exc:
                raise WorkflowDefinitionError(f"the export does not reload: {exc!r}") from exc
            if before != after:
                changed.append(key)
    if changed:
        raise WorkflowDefinitionError(f"the export reloads {changed} to different values")


def _default_inputs(workflow: Any, name: str, cls: Any) -> dict[str, Any]:
    """Config defaults of a task in JSON form, serialised by their input field type."""
    defaults = workflow.get_config_defaults(name)
    if not defaults:
        return {}
    input_type = get_input_type(cls)
    dumped: dict[str, Any] = {}
    for key, value in defaults.items():
        try:
            adapter: TypeAdapter[Any] = TypeAdapter(
                tuple[input_type.model_fields[key].rebuild_annotation()],  # type: ignore[misc, arg-type]
                config=input_type.model_config,
            )
            dumped[key] = adapter.dump_python((value,), mode="json", by_alias=True)[0]
        except (PydanticSchemaGenerationError, TypeError, ValueError) as exc:
            raise DefinitionError(
                f"Cannot export config default '{name}.{key}': {exc}", task=name, field=key
            ) from exc
    exported = cast(dict[str, Any], _jsonable(dumped, name))
    try:
        # The exported form must reload as input through the model's validators.
        type(workflow)._check_default_values(
            name, input_type, copy.deepcopy(exported), workflow.get_config_fields(name)
        )
        _check_lossless(input_type, defaults, exported)
    except (WorkflowDefinitionError, ValueError) as exc:
        raise DefinitionError(
            f"Cannot export config defaults of '{name}': {exc}", task=name
        ) from exc
    return exported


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

    definition = _empty_definition(workflow.name)
    definition["source"]["registered_id"] = registered_id
    reasons = definition["readonly_reasons"]

    has_dependents: set[str] = set()
    for name, cls in workflow.topological_order():
        node: dict[str, Any] = {
            "name": name,
            "task": None,
            "config_fields": sorted(workflow.get_config_fields(name)),
        }
        if hasattr(cls, "_inner_workflow"):
            reasons.append(f"Task '{name}' is a nested workflow")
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
        # Per-instance config defaults become ordinary input values.
        definition["inputs"][name] = _default_inputs(workflow, name, cls)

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
        if not node.get("task"):
            raise DefinitionError(f"Task '{name}' has no task type", task=name)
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
        entry: dict[str, Any] = {"task": node["task"], "name": node["name"]}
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


def write_definition(
    definition: dict[str, Any],
    out_dir: Path,
    *,
    workflow_only: bool = False,
    backup: bool = False,
    value_filter: ValueFilter | None = None,
) -> dict[str, Any]:
    """Write ``workflow.yaml`` (and ``input.yaml``) for a definition."""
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
    }
