"""Tests for editable workflow definitions and the public introspection helpers."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import BaseModel

from taskmaestro import (
    ConfigLoadError,
    EmptyConfig,
    ExecutionContext,
    JobConfiguration,
    JobStatus,
    Task,
    TaskMap,
    Workflow,
    collect,
    load_workflow_from_yaml,
    workflow_task,
)
from taskmaestro.definition import (
    definition_from_workflow,
    describe_yaml,
    load_definition,
    nested_task_type,
    python_workflow_task_id,
    rebase_nested_paths,
    workflow_document,
    write_definition,
)
from taskmaestro.exceptions import DefinitionError
from taskmaestro.introspection import (
    TaskSchemaGenerator,
    describe_yaml_workflow,
    error_payload,
    jsonable,
    model_json_schema,
)
from taskmaestro.task import get_input_type
from taskmaestro.workflow import root_input
from taskmaestro.yaml_config import load_workflow_only, resolve_task
from tests.conftest import (
    AddOne,
    Double,
    FanInTask,
    MergedOutput,
    MergeTask,
    NumberInput,
    NumberOutput,
)

WORKFLOW = """\
# A pipeline.
workflow:
  name: pipeline
  tasks:
    - task: tests.conftest.AddOne
      name: first
      config_fields: [value]
    - task: tests.conftest.Double
      name: second
      depends_on: first
"""


def _write(directory: Path, workflow: str = WORKFLOW, inputs: str | None = None) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "workflow.yaml").write_text(workflow)
    if inputs is not None:
        (directory / "input.yaml").write_text(inputs)
    return directory


class OpaqueAnnotator(TaskSchemaGenerator):
    @classmethod
    def type_annotations(cls, python_type: type[Any]) -> dict[str, Any]:
        return {"x-test-type": python_type.__name__}


def test_load_definition_builds_nodes_edges_and_inputs(tmp_path: Path) -> None:
    folder = _write(tmp_path / "wf", inputs="first: {value: 3}\n")

    definition = load_definition(folder)

    assert [node["name"] for node in definition["nodes"]] == ["first", "second"]
    assert definition["edges"] == [
        {"from": "first", "output": None, "to": "second", "input": None}
    ]
    assert definition["inputs"] == {"first": {"value": 3}, "second": {}}
    assert definition["header_comment"] == "# A pipeline."
    assert definition["editable"] is True


def test_written_definition_loads_and_runs_like_the_original(tmp_path: Path) -> None:
    source = _write(tmp_path / "src", inputs="first: {value: 3}\n")
    definition = load_definition(source)

    result = write_definition(definition, tmp_path / "out")

    assert result["backups"] == []
    reloaded = load_definition(tmp_path / "out")
    for key in ("nodes", "edges", "inputs", "result_task"):
        assert reloaded[key] == definition[key]
    loaded = load_workflow_from_yaml(result["workflow_yaml"], result["input_yaml"])
    assert loaded.run().status == JobStatus.COMPLETED


def test_value_filter_is_applied_to_saved_inputs(tmp_path: Path) -> None:
    definition = load_definition(_write(tmp_path / "src", inputs="first: {value: 3}\n"))

    write_definition(
        definition,
        tmp_path / "out",
        value_filter=lambda values: {k: v for k, v in values.items() if k != "value"},
    )

    assert load_definition(tmp_path / "out")["inputs"]["first"] == {}


def test_backup_keeps_the_first_version_of_existing_files(tmp_path: Path) -> None:
    folder = _write(tmp_path / "wf", inputs="first: {value: 3}\n")
    definition = load_definition(folder)

    result = write_definition(definition, folder, backup=True)

    assert sorted(Path(path).name for path in result["backups"]) == [
        "input.yaml.bak",
        "workflow.yaml.bak",
    ]


def test_schema_generator_annotates_task_types_and_description(tmp_path: Path) -> None:
    folder = _write(tmp_path / "wf", inputs="first: {value: 3}\n")

    definition = load_definition(folder, describe=True, schema_generator=OpaqueAnnotator)

    descriptor = definition["task_types"]["tests.conftest.AddOne"]
    assert descriptor["input_schema"]["x-test-type"] == "NumberInput"
    first = definition["describe"]["tasks"][0]
    assert first["output_schema"]["x-test-type"] == "NumberOutput"


def test_unresolvable_task_makes_definition_read_only(tmp_path: Path) -> None:
    workflow = WORKFLOW.replace("tests.conftest.Double", "tests.conftest.Missing")
    definition = load_definition(_write(tmp_path / "wf", workflow))

    assert definition["editable"] is False
    with pytest.raises(DefinitionError, match="read-only"):
        write_definition(definition, tmp_path / "out")


def test_invalid_yaml_raises_definition_error(tmp_path: Path) -> None:
    with pytest.raises(DefinitionError, match="parse error"):
        load_definition(_write(tmp_path / "wf", "workflow: [\n"))


def test_definition_from_registered_style_workflow(tmp_path: Path) -> None:
    folder = _write(tmp_path / "wf", inputs="first: {value: 3}\n")
    workflow, _config = load_workflow_only(folder / "workflow.yaml")

    definition = definition_from_workflow(workflow, None, {AddOne: "add_one"})

    first, second = definition["nodes"]
    assert first["task"] == "add_one"
    assert second["task"] == "tests.conftest.Double"
    assert definition["edges"] == [
        {"from": "first", "output": None, "to": "second", "input": None}
    ]


def test_describe_yaml_reports_errors_instead_of_raising(tmp_path: Path) -> None:
    folder = _write(tmp_path / "wf", inputs="first: {value: 3}\n")

    description, error = describe_yaml(folder / "workflow.yaml", folder / "input.yaml")
    assert error is None and description is not None
    assert description["tasks"][0]["provided_config_fields"] == ["value"]

    description, error = describe_yaml(tmp_path / "missing.yaml", None)
    assert description is None
    assert error is not None and error["code"] == "configuration_error"


def test_describe_yaml_workflow_raises_config_load_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigLoadError):
        describe_yaml_workflow(tmp_path / "missing.yaml")


def test_resolve_task_accepts_class_paths_and_rejects_non_tasks() -> None:
    assert resolve_task("tests.conftest.Double") is Double
    with pytest.raises(ConfigLoadError, match="not a Task subclass"):
        resolve_task("tests.conftest.NumberInput")


def test_public_json_helpers() -> None:
    assert jsonable({"path": Path("/tmp/x")}, "task") == {"path": "/tmp/x"}
    payload = error_payload("code", ValueError("boom"), "message", task="t")
    assert payload["task"] == "t" and payload["issues"] == []


def test_model_json_schema_adapts_non_model_types() -> None:
    assert model_json_schema(list[int]) == {"items": {"type": "integer"}, "type": "array"}


def test_definition_error_to_json() -> None:
    error = DefinitionError("bad", task="t", field="f")
    assert error.to_json() == {"message": "bad", "task": "t", "field": "f"}


# --- Loading YAML: graph features ---

COLLECTIONS = "tests.test_collections"

COLLECT_WORKFLOW = f"""\
# Collections.

workflow:
  name: collections
  result_task: listed
  tasks:
    - task: {COLLECTIONS}.ProduceSurface
      name: first
    - task: {COLLECTIONS}.ProduceEnvelope
      name: second
    - task: {COLLECTIONS}.CollectSurfaceList
      name: listed
      depends_on:
        surfaces:
          collect: [first, [second, surface]]
    - task: {COLLECTIONS}.CollectSurfaceDict
      name: keyed
      depends_on:
        surfaces:
          collect: {{top: first, base: [second, surface]}}
extra:
  note: kept
"""


def test_collections_result_task_and_passthrough_round_trip(tmp_path: Path) -> None:
    inputs = "first: {value: 1}\nsecond: {value: 2}\nunknown: {value: 3}\n"
    definition = load_definition(_write(tmp_path / "src", COLLECT_WORKFLOW, inputs))

    assert definition["result_task"] == "listed"
    assert definition["passthrough"] == {"extra": {"note": "kept"}}
    assert "Dropped input values for unknown task 'unknown'" in definition["warnings"]
    assert definition["edges"] == [
        {"from": "first", "output": None, "to": "listed", "input": "surfaces",
         "collect": "list", "key": None},
        {"from": "second", "output": "surface", "to": "listed", "input": "surfaces",
         "collect": "list", "key": None},
        {"from": "first", "output": None, "to": "keyed", "input": "surfaces",
         "collect": "dict", "key": "top"},
        {"from": "second", "output": "surface", "to": "keyed", "input": "surfaces",
         "collect": "dict", "key": "base"},
    ]  # fmt: skip

    result = write_definition(definition, tmp_path / "out")

    reloaded = load_definition(tmp_path / "out")
    for key in ("nodes", "edges", "inputs", "result_task", "passthrough", "header_comment"):
        assert reloaded[key] == definition[key]
    loaded = load_workflow_from_yaml(result["workflow_yaml"], result["input_yaml"])
    assert loaded.run().status == JobStatus.COMPLETED


MAP_WORKFLOW = """\
workflow:
  name: mapped
  tasks:
    - task: tests.conftest.AddOne
    - task: tests.test_mapping.MappedNumber
      depends_on: {base: tests.conftest.AddOne}
      config_fields: [multiplier]
      map: {over: items, key_as: item_name, value_as: amount, error_mode: collect_all}
    - task: tests.test_mapping.SumAggregate
      depends_on: {values: [tests.test_mapping.MappedNumber, root]}
"""


def test_mapped_task_round_trip(tmp_path: Path) -> None:
    inputs = (
        "add_one: {value: 1}\n"
        "mapped_number: {multiplier: 2, items: {a: 1, b: 2}, stray: 5}\n"
        "sum_aggregate:\n"
    )
    definition = load_definition(_write(tmp_path / "src", MAP_WORKFLOW, inputs))

    mapped = definition["nodes"][1]
    assert mapped["map"] == {
        "over": "items",
        "key_as": "item_name",
        "value_as": "amount",
        "error_mode": "collect_all",
    }
    assert definition["inputs"]["mapped_number"] == {"multiplier": 2, "items": {"a": 1, "b": 2}}
    assert definition["inputs"]["sum_aggregate"] == {}
    assert any("mapped_number.stray" in warning for warning in definition["warnings"])

    result = write_definition(definition, tmp_path / "out")

    assert "error_mode: collect_all" in Path(result["workflow_yaml"]).read_text()
    assert load_definition(tmp_path / "out")["inputs"] == definition["inputs"]
    loaded = load_workflow_from_yaml(result["workflow_yaml"], result["input_yaml"])
    assert loaded.run().status == JobStatus.COMPLETED


LINEAR_WORKFLOW = """\
workflow:
  name: linear
  tasks:
    - task: tests.conftest.AddOne
    - task: tests.conftest.Double
      name: twice
    - task: tests.conftest.Double
      name: again
"""


def test_linear_workflow_is_chained_and_saved_explicitly(tmp_path: Path) -> None:
    definition = load_definition(_write(tmp_path / "src", LINEAR_WORKFLOW))

    assert [(edge["from"], edge["to"]) for edge in definition["edges"]] == [
        ("add_one", "twice"),
        ("twice", "again"),
    ]
    assert any("chained in file order" in warning for warning in definition["warnings"])
    assert list(definition["task_types"]) == ["tests.conftest.AddOne", "tests.conftest.Double"]

    definition["edges"] = []
    result = write_definition(definition, tmp_path / "out", workflow_only=True)

    assert result["input_yaml"] is None
    assert "depends_on: {}" in Path(result["workflow_yaml"]).read_text()


def test_wired_config_fields_are_dropped(tmp_path: Path) -> None:
    workflow = """\
workflow:
  name: wired
  tasks:
    - task: tests.conftest.AddOne
      name: first
    - task: tests.conftest.Double
      name: second
      config_fields: [value]
      depends_on: {value: [first, value]}
"""
    definition = load_definition(_write(tmp_path / "wf", workflow, "second: {value: 5}\n"))

    assert definition["nodes"][1]["config_fields"] == []
    assert definition["inputs"]["second"] == {}
    assert any("connected to an upstream task" in w for w in definition["warnings"])


INNER = """\
workflow:
  name: inner
  tasks:
    - task: tests.conftest.Double
      name: twice
    - task: tests.conftest.Double
      name: again
      depends_on: twice
"""

OUTER = """\
workflow:
  name: outer
  tasks:
    - task: tests.conftest.AddOne
      name: first
      config_fields: [value]
    - workflow: ../inner/workflow.yaml
      name: nested
      depends_on: first
"""


def _nested_folders(tmp_path: Path, outer: str = OUTER) -> Path:
    _write(tmp_path / "inner", INNER)
    return _write(tmp_path / "outer", outer, "first: {value: 2}\n")


def test_nested_workflow_is_an_editable_node_with_a_task_type(tmp_path: Path) -> None:
    definition = load_definition(_nested_folders(tmp_path))

    assert definition["editable"] is True
    nested = definition["nodes"][1]
    assert nested["task"] == "workflow:../inner/workflow.yaml"
    assert nested["workflow"] == "../inner/workflow.yaml"
    descriptor = definition["task_types"][nested["task"]]
    assert descriptor["input_schema"]["title"] == "NumberOutput"
    assert descriptor["output_schema"]["title"] == "NumberOutput"
    assert definition["task_type_errors"] == {}
    assert nested_task_type(tmp_path / "outer", "../inner/workflow.yaml") == (
        nested["task"],
        descriptor,
    )


def test_nested_task_type_does_not_need_the_outer_folder(tmp_path: Path) -> None:
    _write(tmp_path / "inner", INNER, "twice: {}\n")

    _, descriptor = nested_task_type(
        tmp_path / "unsaved", "../inner/workflow.yaml", "../inner/input.yaml"
    )

    assert descriptor["output_schema"]["title"] == "NumberOutput"


def test_nested_workflow_round_trips_and_runs(tmp_path: Path) -> None:
    folder = _nested_folders(tmp_path)
    definition = load_definition(folder)

    result = write_definition(definition, folder)

    assert "- workflow: ../inner/workflow.yaml" in (folder / "workflow.yaml").read_text()
    assert result["nested"] == {
        "nested": {
            "task": "workflow:../inner/workflow.yaml",
            "workflow": "../inner/workflow.yaml",
            "workflow_input": None,
        }
    }
    reloaded = load_definition(folder)
    for key in ("nodes", "edges", "inputs", "task_types"):
        assert reloaded[key] == definition[key]
    job = load_workflow_from_yaml(result["workflow_yaml"], result["input_yaml"]).run()
    assert job.status == JobStatus.COMPLETED
    assert job.result.value == 12


def test_nested_paths_are_rebased_to_the_output_folder(tmp_path: Path) -> None:
    folder = _nested_folders(tmp_path)
    (tmp_path / "inner" / "input.yaml").write_text("add: {}\n")
    _edit_nested_input(folder, "../inner/input.yaml")
    definition = load_definition(folder)

    result = write_definition(definition, tmp_path / "a" / "b", source_dir=folder)

    nested = load_definition(tmp_path / "a" / "b")["nodes"][1]
    assert nested["workflow"] == "../../inner/workflow.yaml"
    assert nested["workflow_input"] == "../../inner/input.yaml"
    assert nested["task"] == "workflow:../../inner/workflow.yaml?input=../../inner/input.yaml"
    assert result["nested"]["nested"]["task"] == nested["task"]
    assert definition["nodes"][1]["workflow"] == "../inner/workflow.yaml"


def test_nested_paths_are_rebased_from_the_target_of_a_linked_folder(tmp_path: Path) -> None:
    folder = _nested_folders(tmp_path)
    link = tmp_path / "links" / "deep" / "outer"
    link.parent.mkdir(parents=True)
    link.symlink_to(folder, target_is_directory=True)
    definition = load_definition(link)

    write_definition(definition, tmp_path / "a" / "b", source_dir=link)
    write_definition(definition, link, source_dir=link)

    rebased = load_definition(tmp_path / "a" / "b")["nodes"][1]
    assert rebased["workflow"] == "../../inner/workflow.yaml"
    assert load_definition(folder)["nodes"][1]["workflow"] == "../inner/workflow.yaml"


def _edit_nested_input(folder: Path, workflow_input: str) -> None:
    path = folder / "workflow.yaml"
    path.write_text(
        path.read_text().replace(
            "name: nested\n", f"workflow_input: {workflow_input}\n      name: nested\n"
        )
    )


@pytest.mark.parametrize(
    ("inner", "match"),
    [
        (None, "Cannot read file"),
        (
            INNER.replace("depends_on: twice", "")
            + "    - task: tests.conftest.FanInTask\n      depends_on: {a: twice, b: again}\n",
            "multiple root tasks",
        ),
        (OUTER.replace("../inner/workflow.yaml", "../outer/workflow.yaml"), "Recursive"),
    ],
)
def test_unwrappable_nested_workflow_keeps_the_definition_editable(
    tmp_path: Path, inner: str | None, match: str
) -> None:
    folder = _write(tmp_path / "outer", OUTER, "first: {value: 2}\n")
    if inner is not None:
        _write(tmp_path / "inner", inner)

    definition = load_definition(folder)

    assert definition["editable"] is True
    task_id = definition["nodes"][1]["task"]
    assert task_id not in definition["task_types"]
    assert match in definition["task_type_errors"][task_id]
    with pytest.raises(DefinitionError, match=match):
        nested_task_type(folder, "../inner/workflow.yaml")


CONFIGURED_INNER = """\
workflow:
  name: inner
  result_task: twice
  tasks:
    - task: tests.conftest.AddOne
      name: start
      config_fields: [value]
    - task: tests.conftest.Double
      name: twice
      depends_on: start
"""

# A second task with a `value` field renames the input `value` to `start_value`
RENAMED_INNER = (
    CONFIGURED_INNER
    + """\
    - task: tests.conftest.AddOne
      name: extra
      config_fields: [value]
"""
)

CONFIGURED_OUTER = """\
workflow:
  name: outer
  tasks:
    - workflow: ../inner/workflow.yaml
      name: nested
      config_fields: [value]
"""

CONNECTED_OUTER = """\
workflow:
  name: outer
  tasks:
    - task: tests.conftest.AddOne
      name: first
      config_fields: [value]
    - workflow: ../inner/workflow.yaml
      name: nested
      depends_on: {value: [first, value]}
"""


# Outer workflows giving the nested input `value` a value, or connecting it
NESTED_INPUT_CASES = [
    (CONFIGURED_OUTER, "nested: {value: 100}\n", "has a value for"),
    (CONNECTED_OUTER, "first: {value: 1}\n", "connects"),
]


@pytest.mark.parametrize(("outer", "inputs", "action"), NESTED_INPUT_CASES)
def test_inputs_of_a_nested_workflow_load_without_warnings(
    tmp_path: Path, outer: str, inputs: str, action: str
) -> None:
    _write(tmp_path / "inner", CONFIGURED_INNER, "start: {value: 5}\n")
    folder = _write(tmp_path / "outer", outer, inputs)

    definition = load_definition(folder)

    assert definition["warnings"] == []
    job = load_workflow_from_yaml(folder / "workflow.yaml", folder / "input.yaml").run()
    assert job.status == JobStatus.COMPLETED


@pytest.mark.parametrize(("outer", "inputs", "action"), NESTED_INPUT_CASES)
def test_inputs_the_nested_workflow_no_longer_has_are_warned_about_and_kept(
    tmp_path: Path, outer: str, inputs: str, action: str
) -> None:
    _write(tmp_path / "inner", RENAMED_INNER, "start: {value: 5}\nextra: {value: 7}\n")
    folder = _write(tmp_path / "outer", outer, inputs)

    definition = load_definition(folder)

    assert definition["editable"] is True
    assert definition["warnings"] == [
        f"Task 'nested' {action} 'value', which is not an input of the nested workflow "
        "'../inner/workflow.yaml'; it may have been renamed to 'extra_value', 'start_value'"
    ]
    if outer == CONFIGURED_OUTER:
        assert definition["inputs"]["nested"] == {"value": 100}


def test_unnamed_nested_entry_is_named_after_its_workflow(tmp_path: Path) -> None:
    unnamed = OUTER.replace("      name: nested\n", "").replace("depends_on: first", "")
    folder = _nested_folders(tmp_path, unnamed)

    assert load_definition(folder)["nodes"][1]["name"] == "inner"

    # Without a readable inner workflow, the file name is used.
    (tmp_path / "inner" / "workflow.yaml").unlink()
    assert load_definition(folder)["nodes"][1]["name"] == "workflow"


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"workflow": ""}, "invalid nested workflow"),
        ({"workflow": 3}, "invalid nested workflow"),
        ({"workflow_input": 3}, "invalid workflow input"),
    ],
)
def test_saving_rejects_invalid_nested_paths(
    tmp_path: Path, change: dict[str, Any], match: str
) -> None:
    definition = load_definition(_nested_folders(tmp_path))
    definition["nodes"][1].update(change)

    with pytest.raises(DefinitionError, match=match):
        write_definition(definition, tmp_path / "outer")


def test_absolute_nested_paths_are_not_rebased(tmp_path: Path) -> None:
    folder = _nested_folders(tmp_path)
    inner = (tmp_path / "inner" / "workflow.yaml").as_posix()
    definition = load_definition(folder)
    definition["nodes"][1]["workflow"] = inner

    write_definition(definition, tmp_path / "a" / "b", source_dir=folder)

    assert load_definition(tmp_path / "a" / "b")["nodes"][1]["workflow"] == inner


def test_nested_paths_on_another_drive_become_absolute(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = _nested_folders(tmp_path)
    definition = load_definition(folder)

    def other_drive(path: str, start: str) -> str:
        raise ValueError("path is on mount 'C:', start on mount 'D:'")

    monkeypatch.setattr("taskmaestro.definition.os.path.relpath", other_drive)
    rebased = rebase_nested_paths(definition, folder, tmp_path / "a")

    assert rebased["nodes"][1]["workflow"] == (tmp_path / "inner" / "workflow.yaml").as_posix()


def test_saving_rejects_a_missing_nested_workflow(tmp_path: Path) -> None:
    definition = load_definition(_nested_folders(tmp_path))

    with pytest.raises(DefinitionError, match="does not exist"):
        write_definition(definition, tmp_path / "a" / "b")


def test_nested_workflow_imports_task_modules_from_its_own_folder(tmp_path: Path) -> None:
    folder = _nested_folders(tmp_path)
    (tmp_path / "inner" / "inner_tasks_only_here.py").write_text(
        "from tests.conftest import Double\n\n\nclass Local(Double):\n    name = 'local'\n"
    )
    _write(
        tmp_path / "inner",
        INNER.replace("tests.conftest.Double", "inner_tasks_only_here.Local", 1),
    )

    definition = load_definition(folder)

    assert definition["task_type_errors"] == {}
    job = load_workflow_from_yaml(folder / "workflow.yaml", folder / "input.yaml").run()
    assert job.status == JobStatus.COMPLETED


def test_undescribable_task_makes_definition_read_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*args: Any) -> dict[str, Any]:
        raise ValueError("no schema")

    monkeypatch.setattr("taskmaestro.definition.task_descriptor", fail)

    definition = load_definition(_write(tmp_path / "wf"))

    assert (
        "Cannot describe task 'tests.conftest.AddOne': no schema"
        in (definition["readonly_reasons"])
    )


def _two_add_ones(depends_on: str) -> str:
    return f"""\
workflow:
  name: refs
  tasks:
    - task: tests.conftest.AddOne
      name: a
    - task: tests.conftest.AddOne
      name: b
    - task: tests.conftest.Double
      depends_on: {depends_on}
"""


@pytest.mark.parametrize(
    ("workflow", "inputs", "match"),
    [
        ("workflow: [\n", None, "YAML parse error"),
        ("- a\n", None, "mapping at top level"),
        ("workflow: {}\n", None, "schema validation error"),
        (WORKFLOW + "extra: .nan\n", None, "not a finite number"),
        (WORKFLOW, "- a\n", "Input YAML file must contain a mapping"),
        (WORKFLOW, "first: 3\n", "Input value for task 'first' must be a mapping"),
        (WORKFLOW, "first: [\n", "Input YAML parse error"),
        (_two_add_ones("missing"), None, "Dependency 'missing' for task 'double' not found"),
        (_two_add_ones("tests.conftest.AddOne"), None, "is ambiguous"),
        (_two_add_ones("[a, b, c]"), None, "Invalid dependency \\['a', 'b', 'c'\\] on"),
        (_two_add_ones("{value: [a, b, c]}"), None, "for field 'value'"),
        (_two_add_ones("{value: {collect: a}}"), None, "must be a list or mapping"),
        (
            LINEAR_WORKFLOW.replace("      name: again\n", "").replace("      name: twice\n", ""),
            None,
            "Duplicate task name",
        ),
        (WORKFLOW.replace("tasks:", "result_task: missing\n  tasks:"), None, "not found"),
    ],
)
def test_load_definition_errors(
    tmp_path: Path, workflow: str, inputs: str | None, match: str
) -> None:
    with pytest.raises(DefinitionError, match=match):
        load_definition(_write(tmp_path / "wf", workflow, inputs))


def test_load_definition_reports_unreadable_folder(tmp_path: Path) -> None:
    with pytest.raises(DefinitionError, match="Cannot read"):
        load_definition(tmp_path / "missing")


# --- Registered workflows ---


def test_definition_from_builder_workflow_with_collections_and_map() -> None:
    from tests import test_collections as coll
    from tests import test_mapping as mapping

    workflow = (
        Workflow.builder("built", result_task="first")
        .add_task(coll.ProduceSurface, name="first")
        .add_task(coll.ProduceEnvelope, name="second")
        .add_task(
            coll.CollectSurfaceList,
            name="listed",
            depends_on={"surfaces": collect("first", ("second", "surface"))},
        )
        .add_task(
            coll.CollectSurfaceDict,
            name="keyed",
            depends_on={"surfaces": collect(top="first", base=("second", "surface"))},
        )
        .add_task(AddOne, name="seed")
        .add_task(mapping.ProduceEnvelope, name="envelope")
        .add_task(Double, name="whole", depends_on=("envelope", "number"))
        .add_task(
            mapping.MappedNumber,
            depends_on={"base": "seed"},
            config_fields=["multiplier"],
            mapped_over=TaskMap(over="items", key_as="item_name", value_as="amount"),
        )
        .add_task(mapping.SumAggregate, depends_on={"values": ("mapped_number", "root")})
        .add_task(FanInTask, name="fan_in", depends_on={"a": ("envelope", "number"), "b": "whole"})
        .build()
    )

    definition = definition_from_workflow(
        workflow, "registered", {}, describe=True, schema_generator=OpaqueAnnotator
    )

    assert definition["editable"] is True
    assert definition["source"]["registered_id"] == "registered"
    assert definition["result_task"] == "first"
    edges = {(e["from"], e["to"], e["input"], e.get("key")) for e in definition["edges"]}
    assert ("second", "keyed", "surfaces", "base") in edges
    assert ("first", "listed", "surfaces", None) in edges
    assert ("envelope", "whole", None, None) in edges
    assert ("envelope", "fan_in", "a", None) in edges
    assert ("whole", "fan_in", "b", None) in edges
    mapped = next(n for n in definition["nodes"] if n["name"] == "mapped_number")
    assert mapped["map"]["over"] == "items"
    assert definition["describe"]["tasks"][0]["input_schema"]["x-test-type"] == "NumberInput"


def test_definition_from_workflow_with_unreferenceable_tasks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class LocalTask(Task[NumberInput, NumberOutput]):
        name = "local"

        def run(self, input: NumberInput, ctx: ExecutionContext) -> NumberOutput:
            return NumberOutput(value=input.value)

    Renamed = type("Renamed", (LocalTask,), {"name": "renamed", "__qualname__": "Renamed"})
    Renamed.__module__ = "tests.no_such_module"
    Shadowed = type("AddOne", (LocalTask,), {"name": "shadowed", "__qualname__": "AddOne"})
    Shadowed.__module__ = "tests.conftest"
    inner = Workflow.builder("inner").add_task(AddOne).build()

    workflow = (
        Workflow.builder("outer", result_task="nested")
        .add_task(LocalTask)
        .add_task(Renamed)
        .add_task(Shadowed)
        .add_task(workflow_task(inner, name="nested"))
        .build()
    )

    def fail(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raise ValueError("cannot describe")

    monkeypatch.setattr("taskmaestro.definition.describe_workflow", fail)

    definition = definition_from_workflow(workflow, None, {}, describe=True)

    assert definition["editable"] is False
    reasons = definition["readonly_reasons"]
    assert sum("cannot be referenced from YAML" in reason for reason in reasons) == 3
    assert any(
        reason.startswith("Task 'nested' runs the workflow 'inner', which is built in Python")
        for reason in reasons
    )
    assert definition["describe"] is None
    assert definition["describe_error"] == {"code": "describe_error", "message": "cannot describe"}


def test_python_nested_workflow_is_a_described_read_only_node() -> None:
    inner = Workflow.builder("inner").add_task(Double).build()
    workflow = (
        Workflow.builder("outer", result_task="nested")
        .add_task(AddOne)
        .add_task(inner.as_task(name="nested"), depends_on="add_one")
        .build()
    )

    definition = definition_from_workflow(workflow, "demo.outer", {})

    assert definition["editable"] is False
    nested = definition["nodes"][1]
    assert nested["task"] == python_workflow_task_id("nested") == "python-workflow:nested"
    assert nested["python_workflow"] == "inner"
    descriptor = definition["task_types"][nested["task"]]
    assert descriptor["input_schema"]["title"] == "NumberOutput"
    assert descriptor["output_schema"]["title"] == "NumberOutput"
    assert definition["readonly_reasons"] == [
        "Task 'nested' runs the workflow 'inner', which is built in Python "
        "(as_task() or workflow_task()); only nested workflows from a YAML file can be saved"
    ]

    # Clearing the read-only flag does not make the wrapper saveable
    definition["editable"] = True
    with pytest.raises(DefinitionError, match="built in Python"):
        workflow_document(definition)


# --- Saving: validation ---


def _saveable(tmp_path: Path) -> dict[str, Any]:
    return load_definition(_write(tmp_path / "src", COLLECT_WORKFLOW))


def _edit(definition: dict[str, Any], change: str) -> None:
    nodes = definition["nodes"]
    edges = definition["edges"]
    if change == "name":
        definition["name"] = "not valid"
    elif change == "no_nodes":
        definition["nodes"] = []
    elif change == "node_name":
        nodes[0]["name"] = "1st"
    elif change == "duplicate_node":
        nodes[1]["name"] = "first"
    elif change == "no_task":
        nodes[0]["task"] = None
    elif change == "unknown_edge":
        edges[0]["from"] = "ghost"
    elif change == "result_task":
        definition["result_task"] = "ghost"
    elif change == "mixed_whole_and_fields":
        edges.append({"from": "second", "output": None, "to": "listed", "input": None})
    elif change == "two_whole":
        edges[:] = [
            {"from": "first", "output": None, "to": "second", "input": None},
            {"from": "listed", "output": None, "to": "second", "input": None},
        ]
    elif change == "double_field":
        edges[:] = [
            {"from": "first", "output": None, "to": "second", "input": "value"},
            {"from": "listed", "output": None, "to": "second", "input": "value"},
        ]
    elif change == "collect_kind":
        edges[0]["collect"] = "set"
    elif change == "collect_mixed":
        edges[1]["collect"] = "dict"
        edges[1]["key"] = "k"
    elif change == "collect_and_direct":
        edges.insert(0, {"from": "second", "output": None, "to": "listed", "input": "surfaces"})
    elif change == "collect_no_key":
        edges[2]["key"] = ""
    elif change == "collect_duplicate_key":
        edges[3]["key"] = "top"
    else:
        nodes[0]["map"] = {
            "map_type": "oops",
            "map_name": {"over": "1", "key_as": "k", "value_as": "v"},
            "map_same": {"over": "i", "key_as": "k", "value_as": "k"},
            "map_mode": {"over": "i", "key_as": "k", "value_as": "v", "error_mode": "x"},
        }[change]


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ("name", "Invalid workflow name"),
        ("no_nodes", "no tasks"),
        ("node_name", "Invalid task name '1st'"),
        ("duplicate_node", "Duplicate task name 'first'"),
        ("no_task", "has no task type"),
        ("unknown_edge", "unknown task 'ghost'"),
        ("result_task", "Unknown result task 'ghost'"),
        ("mixed_whole_and_fields", "whole input"),
        ("two_whole", "more than one connection to its whole input"),
        ("double_field", "'second.value' has more than one connection"),
        ("collect_kind", "Unknown collect kind 'set'"),
        ("collect_mixed", "mixes collected and direct"),
        ("collect_and_direct", "mixes collected and direct"),
        ("collect_no_key", "has no key"),
        ("collect_duplicate_key", "Duplicate key 'top'"),
        ("map_type", "Invalid map for task"),
        ("map_name", "Invalid map 'over'"),
        ("map_same", "for both the key and the value"),
        ("map_mode", "Invalid map error mode 'x'"),
    ],
)
def test_write_definition_rejects_invalid_definitions(
    tmp_path: Path, change: str, match: str
) -> None:
    definition = _saveable(tmp_path)
    _edit(definition, change)

    with pytest.raises(DefinitionError, match=match):
        write_definition(definition, tmp_path / "out")


def test_failed_write_keeps_the_original_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = _write(tmp_path / "wf")
    definition = load_definition(folder)

    def fail(*args: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr("taskmaestro.definition.os.replace", fail)

    with pytest.raises(OSError, match="disk full"):
        write_definition(definition, folder)
    assert (folder / "workflow.yaml").read_text() == WORKFLOW
    assert sorted(path.name for path in folder.iterdir()) == ["workflow.yaml"]


DISPLAY_WORKFLOW = """\
workflow:
  name: pipeline
  display_name: My pipeline
  tasks:
    - task: tests.conftest.AddOne
      name: first
      display_name: First step
      config_fields: [value]
    - task: tests.conftest.Double
      name: second
      depends_on: first
"""


def test_display_names_round_trip_and_unset_values_are_not_written(tmp_path: Path) -> None:
    definition = load_definition(_write(tmp_path / "src", DISPLAY_WORKFLOW), describe=True)
    assert definition["display_name"] == "My pipeline"
    assert [node["display_name"] for node in definition["nodes"]] == ["First step", None]
    assert definition["describe"]["display_name"] == "My pipeline"
    assert [task["display_name"] for task in definition["describe"]["tasks"]] == [
        "First step",
        "second",
    ]

    definition["nodes"][1]["display_name"] = "Second step"
    write_definition(definition, tmp_path / "out")
    reloaded = load_definition(tmp_path / "out")
    assert reloaded["display_name"] == "My pipeline"
    assert [node["display_name"] for node in reloaded["nodes"]] == ["First step", "Second step"]

    plain = load_definition(_write(tmp_path / "plain"))
    assert plain["display_name"] is None
    write_definition(plain, tmp_path / "plain_out")
    assert "display_name" not in (tmp_path / "plain_out" / "workflow.yaml").read_text()


def test_definition_from_workflow_keeps_explicit_display_names() -> None:
    builder = Workflow.builder("wf", display_name="Flow", result_task="double")
    builder.add_task(AddOne, display_name="Start", config_fields=["value"])
    builder.add_task(Double, depends_on="add_one")
    definition = definition_from_workflow(builder.build(), None, {})
    assert definition["display_name"] == "Flow"
    assert [node["display_name"] for node in definition["nodes"]] == ["Start", None]


def test_description_round_trips_and_unset_value_is_not_written(tmp_path: Path) -> None:
    source = DISPLAY_WORKFLOW.replace(
        "  display_name: My pipeline\n",
        "  display_name: My pipeline\n  description: Does things.\n",
    )
    definition = load_definition(_write(tmp_path / "src", source), describe=True)
    assert definition["description"] == "Does things."
    assert definition["describe"]["description"] == "Does things."
    write_definition(definition, tmp_path / "out")
    assert load_definition(tmp_path / "out")["description"] == "Does things."

    plain = load_definition(_write(tmp_path / "plain"))
    assert plain["description"] is None
    write_definition(plain, tmp_path / "plain_out")
    assert "description" not in (tmp_path / "plain_out" / "workflow.yaml").read_text()


def test_definition_from_workflow_keeps_description() -> None:
    builder = Workflow.builder("wf", description="Doubles a number.", result_task="double")
    builder.add_task(AddOne, config_fields=["value"])
    builder.add_task(Double, depends_on="add_one")
    definition = definition_from_workflow(builder.build(), None, {})
    assert definition["description"] == "Doubles a number."


def test_load_definition_rejects_blank_description(tmp_path: Path) -> None:
    source = DISPLAY_WORKFLOW.replace("  display_name: My pipeline\n", "  description: ' '\n")
    with pytest.raises(DefinitionError, match="description must be a non-empty string"):
        load_definition(_write(tmp_path / "src", source))


def test_write_definition_rejects_blank_description(tmp_path: Path) -> None:
    definition = load_definition(_write(tmp_path / "src"))
    definition["description"] = " "
    with pytest.raises(DefinitionError, match="Invalid workflow description"):
        write_definition(definition, tmp_path / "out")


@pytest.mark.parametrize("value", ["", 3])
def test_write_definition_rejects_invalid_display_names(tmp_path: Path, value: Any) -> None:
    definition = load_definition(_write(tmp_path / "src"))
    definition["nodes"][0]["display_name"] = value
    with pytest.raises(DefinitionError, match="Invalid display name"):
        write_definition(definition, tmp_path / "out")


def test_write_definition_rejects_invalid_workflow_display_name(tmp_path: Path) -> None:
    definition = load_definition(_write(tmp_path / "src"))
    definition["display_name"] = " "
    with pytest.raises(DefinitionError, match="Invalid workflow display name"):
        write_definition(definition, tmp_path / "out")


STEPS_INNER = """\
workflow:
  name: steps
  tasks:
    - task: tests.conftest.Step
      name: first
      config_fields: [value]
    - task: tests.conftest.Step
      name: second
      depends_on: {value: [first, value]}
"""

STEPS_OUTER = """\
workflow:
  name: outer
  tasks:
    - task: tests.conftest.OpenCounter
      name: open_counter
    - workflow: ../steps/workflow.yaml
      workflow_input: ../steps/input.yaml
      name: nested
      depends_on: {counter: [open_counter, counter]}
"""

STEPS_ID = "workflow:../steps/workflow.yaml?input=../steps/input.yaml"


def _steps_folders(tmp_path: Path, inner: str = STEPS_INNER) -> Path:
    _write(tmp_path / "steps", inner, "first: {value: 1}\n")
    return _write(tmp_path / "outer", STEPS_OUTER, "{}\n")


def test_unconnected_objects_of_inner_tasks_are_one_input_of_the_nested_task(
    tmp_path: Path,
) -> None:
    folder = _steps_folders(tmp_path)
    definition = load_definition(folder)

    descriptor = definition["task_types"][STEPS_ID]
    assert definition["task_type_errors"] == {}
    assert list(descriptor["input_schema"]["properties"]) == ["counter", "value"]
    assert descriptor["input_schema"]["required"] == ["counter"]
    job = load_workflow_from_yaml(folder / "workflow.yaml", folder / "input.yaml").run()
    assert job.status == JobStatus.COMPLETED
    assert job.result.value == 21


def test_object_config_fields_without_a_value_are_inputs_of_the_nested_task(
    tmp_path: Path,
) -> None:
    inner = STEPS_INNER.replace("config_fields: [value]", "config_fields: [value, counter]")
    folder = _steps_folders(tmp_path, inner)

    job = load_workflow_from_yaml(folder / "workflow.yaml", folder / "input.yaml").run()

    assert job.status == JobStatus.COMPLETED
    assert job.result.value == 21


def test_inner_values_that_are_not_set_are_inputs_of_the_nested_task(tmp_path: Path) -> None:
    folder = _steps_folders(tmp_path)
    (tmp_path / "steps" / "input.yaml").write_text("{}\n")
    (folder / "workflow.yaml").write_text(STEPS_OUTER + "      config_fields: [value]\n")
    (folder / "input.yaml").write_text("nested: {value: 5}\n")

    definition = load_definition(folder)
    assert definition["task_type_errors"] == {}
    schema = definition["task_types"][STEPS_ID]["input_schema"]
    assert schema["required"] == ["counter", "value"]
    assert schema["properties"]["value"]["type"] == "integer"
    job = load_workflow_from_yaml(folder / "workflow.yaml", folder / "input.yaml").run()
    assert job.status == JobStatus.COMPLETED, job.error
    assert job.result.value == 25

    # A value set in neither place is reported for the outer task.
    (folder / "input.yaml").write_text("{}\n")
    with pytest.raises(ConfigLoadError, match="'nested' is missing configuration fields"):
        load_workflow_from_yaml(folder / "workflow.yaml", folder / "input.yaml")


def test_equal_names_of_plain_values_are_separate_inputs(tmp_path: Path) -> None:
    # Two independent tasks that both have a `value`, but share the `counter`.
    inner = STEPS_INNER.replace("depends_on: {value: [first, value]}", "config_fields: [value]")
    inner = inner.replace("  tasks:", "  result_task: second\n  tasks:")
    folder = _steps_folders(tmp_path, inner)
    (tmp_path / "steps" / "input.yaml").write_text("{}\n")

    properties = load_definition(folder)["task_types"][STEPS_ID]["input_schema"]["properties"]

    assert list(properties) == ["counter", "first_value", "second_value"]


def test_config_input_next_to_an_unconfigured_root() -> None:
    builder = Workflow.builder("inner")
    builder.task(AddOne, name="add")
    builder.task(MergeTask, name="merge", depends_on="add", config_fields=["label"])
    middle = Workflow.builder("middle")
    middle.task(workflow_task(builder.build()), name="inner", config_fields=["value", "label"])
    outer = Workflow.builder("outer")
    # The values pass through two levels of nesting.
    outer.task(workflow_task(middle.build()), name="middle", config_fields=["value", "label"])

    config = JobConfiguration({"middle": {"value": 1, "label": "x"}})
    job = outer.build().run(EmptyConfig(), task_config=config)

    assert job.status == JobStatus.COMPLETED, job.error
    assert job.result == MergedOutput(result="x:2")


def test_inner_values_are_the_defaults_of_the_nested_task(tmp_path: Path) -> None:
    inner = STEPS_INNER.replace("depends_on: {value: [first, value]}", "config_fields: [value]")
    inner = inner.replace("  tasks:", "  result_task: second\n  tasks:")
    folder = _steps_folders(tmp_path, inner)
    (tmp_path / "steps" / "input.yaml").write_text("second: {value: 3}\n")
    config_fields = "      config_fields: [first_value, second_value]\n"
    (folder / "workflow.yaml").write_text(STEPS_OUTER + config_fields)

    # The names are the same as when no value is set.
    schema = load_definition(folder)["task_types"][STEPS_ID]["input_schema"]
    assert list(schema["properties"]) == ["counter", "first_value", "second_value"]
    assert schema["required"] == ["counter", "first_value"]
    assert schema["properties"]["second_value"]["default"] == 3

    results = []
    for values in ("{first_value: 1}", "{first_value: 1, second_value: 5}"):
        (folder / "input.yaml").write_text(f"nested: {values}\n")
        job = load_workflow_from_yaml(folder / "workflow.yaml", folder / "input.yaml").run()
        assert job.status == JobStatus.COMPLETED, job.error
        results.append(job.result.value)
    assert results[1] - results[0] == 2


def test_unconfigured_nested_root_keeps_its_values_next_to_another_root() -> None:
    fixed = Workflow.builder("fixed")
    fixed.task(AddOne, name="add", config_fields=["value"])
    nested = workflow_task(
        fixed.build(), name="fixed", job_configuration=JobConfiguration({"add": {"value": 10}})
    )
    middle = Workflow.builder("middle", result_task="fixed")
    middle.task(nested, name="fixed")
    middle.task(AddOne, name="other")
    inputs = middle.build().workflow_inputs()

    # `value` belongs to `other`; the nested workflow keeps its 10.
    assert list(inputs.fields) == ["value"]
    assert root_input(SimpleNamespace(value=1), get_input_type(nested)).model_fields_set == set()


def test_date_of_an_inner_task_is_a_text_default() -> None:
    class Dated(BaseModel):
        day: date

    class DatedTask(Task[Dated, Dated]):
        def run(self, input: Dated, ctx: ExecutionContext) -> Dated:
            return input

    for value in ("2024-02-01", date(2024, 2, 1)):
        builder = Workflow.builder("dated")
        builder.task(DatedTask, name="dated", config_fields=["day"])
        config = JobConfiguration({"dated": {"day": value}})
        nested = workflow_task(builder.build(), job_configuration=config)
        schema = get_input_type(nested).model_json_schema()
        assert schema["properties"]["day"]["default"] == "2024-02-01"
        assert nested().run(EmptyConfig(), ExecutionContext()) == Dated(day=date(2024, 2, 1))


def test_inner_inputs_with_the_same_name_need_the_same_type(tmp_path: Path) -> None:
    clash = "    - task: tests.conftest.OtherStep\n      depends_on: {value: [second, value]}\n"
    folder = _steps_folders(tmp_path, STEPS_INNER + clash)

    definition = load_definition(folder)

    error = definition["task_type_errors"][STEPS_ID]
    assert "Workflow input 'counter' is CounterRef for task 'first'" in error
    assert "OtherCounterRef for task 'other_step'" in error


def test_inner_workflow_with_open_inputs_runs_only_as_a_nested_task(tmp_path: Path) -> None:
    _steps_folders(tmp_path)
    inner = tmp_path / "steps"

    with pytest.raises(ConfigLoadError, match="needs 'counter' from the workflow input"):
        load_workflow_from_yaml(inner / "workflow.yaml", inner / "input.yaml")
    description, error = describe_yaml(inner / "workflow.yaml", inner / "input.yaml")
    assert error is None
    assert description is not None
    assert [task["missing_config_fields"] for task in description["tasks"]] == [[], []]
