"""Tests for per-instance config_defaults."""

from __future__ import annotations

from enum import Enum
from typing import Annotated, Any

import pytest
from pydantic import (
    AliasChoices,
    AliasPath,
    BaseModel,
    ConfigDict,
    Field,
    Json,
    PlainSerializer,
    SecretStr,
)

from taskmaestro import (
    ContextFlag,
    ExecutionContext,
    Job,
    JobConfiguration,
    Runner,
    Task,
    Workflow,
    workflow_task,
)
from taskmaestro.definition import definition_from_workflow
from taskmaestro.exceptions import (
    ContextValueMissingError,
    DefinitionError,
    WorkflowDefinitionError,
)
from taskmaestro.introspection import describe_workflow, missing_config_fields
from taskmaestro.job import EmptyConfig, JobStatus
from tests.conftest import ConfigOnlyOutput, ConfigOnlyTask, NumberInput, NumberOutput


class Kind(Enum):
    TOP = "top"
    BASE = "base"


class SurfaceInput(BaseModel):
    depth: float = Field(gt=0)
    kind: Kind = Kind.TOP


class SurfaceOutput(BaseModel):
    depth: float
    kind: Kind


class CreateSurface(Task[SurfaceInput, SurfaceOutput]):
    name = "create_surface"

    def run(self, input: SurfaceInput, ctx: ExecutionContext) -> SurfaceOutput:
        return SurfaceOutput(depth=input.depth, kind=input.kind)


def _surfaces() -> Workflow:
    builder = Workflow.builder("surfaces")
    for name, depth in (("top", 1000.0), ("middle", 1200.0), ("base", 1500.0)):
        builder.task(
            CreateSurface,
            name=name,
            config_fields=["depth"],
            config_defaults={"depth": depth},
        )
    builder.set_result_task("base")
    return builder.build()


def _run(workflow: Workflow, config: dict[str, dict[str, Any]] | None = None) -> Job[Any]:
    jc = JobConfiguration(config) if config is not None else None
    return Runner().run(Job(workflow, EmptyConfig(), job_configuration=jc))


def _outputs(job: Job[Any]) -> dict[str, Any]:
    return {r.task_name: r.output for r in job.task_results}


class TestBehaviour:
    def test_each_instance_uses_its_own_default(self) -> None:
        job = _run(_surfaces())

        assert job.status == JobStatus.COMPLETED
        depths = {name: out.depth for name, out in _outputs(job).items()}
        assert depths == {"top": 1000.0, "middle": 1200.0, "base": 1500.0}

    def test_supplied_value_overrides_default(self) -> None:
        job = _run(_surfaces(), {"middle": {"depth": 1250.0}})

        assert _outputs(job)["middle"].depth == 1250.0
        assert _outputs(job)["top"].depth == 1000.0

    def test_job_configuration_is_the_effective_configuration(self) -> None:
        job = Job(
            _surfaces(),
            EmptyConfig(),
            job_configuration=JobConfiguration({"top": {"depth": 1.0, "kind": "base"}}),
        )

        assert job.job_configuration is not None
        assert job.job_configuration.get_config_for_task("top") == {"depth": 1.0, "kind": "base"}
        assert job.job_configuration.get_config_for_task("base") == {"depth": 1500.0}

    def test_partial_defaults_still_require_the_rest(self) -> None:
        builder = Workflow.builder("partial")
        builder.task(ConfigOnlyTask, config_fields=["path", "count"], config_defaults={"count": 2})
        workflow = builder.build()

        with pytest.raises(
            WorkflowDefinitionError, match=r"missing configuration fields \['path'\]"
        ):
            Job(workflow, EmptyConfig())
        job = _run(workflow, {"config_only_task": {"path": "a"}})
        assert job.result == ConfigOnlyOutput(summary="ax2")

    def test_jobs_do_not_share_mutable_defaults(self) -> None:
        class ListInput(BaseModel):
            items: list[int]

        class Append(Task[ListInput, NumberOutput]):
            name = "append"

            def run(self, input: ListInput, ctx: ExecutionContext) -> NumberOutput:
                return NumberOutput(value=len(input.items))

        builder = Workflow.builder("lists")
        builder.task(Append, config_fields=["items"], config_defaults={"items": [1]})
        workflow = builder.build()
        job = Job(workflow, EmptyConfig())
        assert job.job_configuration is not None
        job.job_configuration.get_config_for_task("append")["items"].append(2)

        assert workflow.get_config_defaults("append") == {"items": [1]}

    def test_workflows_without_defaults_keep_their_configuration(self) -> None:
        workflow = (
            Workflow.builder("plain")
            .add_task(ConfigOnlyTask, config_fields=["path", "count"])
            .build()
        )
        jc = JobConfiguration({"config_only_task": {"path": "a", "count": 1}})

        assert Job(workflow, EmptyConfig(), job_configuration=jc).job_configuration is jc

    def test_mapped_task_shared_field_can_be_defaulted(self) -> None:
        class ItemInput(BaseModel):
            key: str
            value: int
            scale: int

        class Item(Task[ItemInput, NumberOutput]):
            name = "item"

            def run(self, input: ItemInput, ctx: ExecutionContext) -> NumberOutput:
                return NumberOutput(value=input.value * input.scale)

        builder = Workflow.builder("mapped")
        builder.map_task(
            Item,
            over="items",
            key_as="key",
            value_as="value",
            config_fields=["scale"],
            config_defaults={"scale": 10},
        )
        job = _run(builder.build(), {"item": {"items": {"a": 1, "b": 2}}})

        assert job.status == JobStatus.COMPLETED
        assert {k: v.value for k, v in job.result.root.items()} == {"a": 10, "b": 20}


class TestBuildValidation:
    def _build(self, **defaults: Any) -> Workflow:
        builder = Workflow.builder("wf")
        builder.task(CreateSurface, config_fields=["depth"], config_defaults=defaults)
        return builder.build()

    def test_key_must_be_a_config_field(self) -> None:
        with pytest.raises(WorkflowDefinitionError, match="not listed in config_fields"):
            self._build(kind="top")

    def test_key_must_be_an_input_field(self) -> None:
        builder = Workflow.builder("wf")
        builder.task(CreateSurface, config_fields=["depth", "nope"], config_defaults={"nope": 1})
        with pytest.raises(WorkflowDefinitionError, match="not a field of SurfaceInput"):
            builder.build()

    def test_value_type_is_checked(self) -> None:
        with pytest.raises(
            WorkflowDefinitionError, match=r"Invalid config default 'create_surface\.depth'"
        ):
            self._build(depth="deep")

    def test_field_constraints_are_checked(self) -> None:
        with pytest.raises(WorkflowDefinitionError, match="Invalid config default"):
            self._build(depth=-1.0)

    def test_builder_input_is_copied(self) -> None:
        defaults: dict[str, Any] = {"depth": 1.0}
        builder = Workflow.builder("wf")
        builder.task(CreateSurface, config_fields=["depth"], config_defaults=defaults)
        defaults["depth"] = 2.0

        assert builder.build().get_config_defaults("create_surface") == {"depth": 1.0}

    def test_aliased_field_is_rejected(self) -> None:
        class AliasedInput(BaseModel):
            depth: float = Field(alias="top_depth")

        class Aliased(Task[AliasedInput, NumberOutput]):
            name = "aliased"

            def run(self, input: AliasedInput, ctx: ExecutionContext) -> NumberOutput:
                return NumberOutput(value=int(input.depth))

        builder = Workflow.builder("wf")
        builder.task(Aliased, config_fields=["depth"], config_defaults={"depth": 1.0})
        with pytest.raises(
            WorkflowDefinitionError,
            match=r"'aliased\.depth' targets an aliased field.*populate_by_name on AliasedInput",
        ):
            builder.build()

    @pytest.mark.parametrize(
        "field",
        [
            Field(alias="value"),
            Field(validation_alias=AliasChoices("value", "legacy_value")),
            Field(validation_alias=AliasChoices(AliasPath("value"), "legacy_value")),
        ],
        ids=["self-alias", "alias-choices", "alias-path"],
    )
    def test_alias_accepting_the_field_name_is_allowed(self, field: Any) -> None:
        self._run_aliased(
            type("Input", (BaseModel,), {"__annotations__": {"value": int}, "value": field})
        )

    def test_populate_by_name_allows_aliased_field(self) -> None:
        class PopulatedInput(BaseModel):
            model_config = ConfigDict(populate_by_name=True)
            value: int = Field(alias="external")

        self._run_aliased(PopulatedInput)

    def _run_aliased(self, input_type: type[BaseModel]) -> None:
        class Echo(Task[input_type, NumberOutput]):  # type: ignore[valid-type]
            name = "echo"

            def run(self, input: Any, ctx: ExecutionContext) -> NumberOutput:
                return NumberOutput(value=input.value)

        builder = Workflow.builder("wf")
        builder.task(Echo, config_fields=["value"], config_defaults={"value": 4})
        job = _run(builder.build())

        assert job.result == NumberOutput(value=4)

    def test_field_named_config_defaults_still_takes_a_dependency(self) -> None:
        class OddInput(BaseModel):
            config_defaults: int

        class Odd(Task[OddInput, NumberOutput]):
            name = "odd"

            def run(self, input: OddInput, ctx: ExecutionContext) -> NumberOutput:
                return NumberOutput(value=input.config_defaults)

        class Source(Task[NumberInput, OddInput]):
            name = "source"

            def run(self, input: NumberInput, ctx: ExecutionContext) -> OddInput:
                return OddInput(config_defaults=input.value)

        builder = Workflow.builder("odd")
        source = builder.task(Source)
        builder.task(Odd, config_defaults=source.field("config_defaults"))  # type: ignore[arg-type]
        job = builder.build().run(NumberInput(value=4))

        assert job.result == NumberOutput(value=4)


class TestIntegrations:
    def test_context_flag_key_can_be_defaulted(self) -> None:
        builder = Workflow.builder("flag")
        builder.task(ContextFlag, config_fields=["key"], config_defaults={"key": "missing"})
        job = Job(builder.build(), EmptyConfig())

        with pytest.raises(ContextValueMissingError, match="'missing'"):
            Runner().run(job)

    def test_workflow_task_needs_no_job_configuration_when_defaulted(self) -> None:
        wrapped = workflow_task(_surfaces(), name="inner")
        outer = Workflow.builder("outer")
        outer.task(wrapped)
        job = _run(outer.build())

        assert job.status == JobStatus.COMPLETED
        assert job.result == SurfaceOutput(depth=1500.0, kind=Kind.TOP)

    def test_workflow_task_takes_config_without_a_value_as_input(self) -> None:
        builder = Workflow.builder("inner")
        builder.task(ConfigOnlyTask, config_fields=["path", "count"], config_defaults={"count": 2})
        outer = Workflow.builder("outer")
        outer.task(workflow_task(builder.build()), name="wrapped", config_fields=["path"])
        job = Job(
            outer.build(),
            EmptyConfig(),
            job_configuration=JobConfiguration({"wrapped": {"path": "a"}}),
        )

        assert Runner().run(job).result == ConfigOnlyOutput(summary="ax2")

    def test_workflow_task_accepts_config_filled_by_job_configuration(self) -> None:
        builder = Workflow.builder("inner")
        builder.task(ConfigOnlyTask, config_fields=["path", "count"], config_defaults={"count": 2})
        wrapped = workflow_task(
            builder.build(),
            job_configuration=JobConfiguration({"config_only_task": {"path": "a"}}),
        )
        outer = Workflow.builder("outer")
        outer.task(wrapped)

        assert _run(outer.build()).result == ConfigOnlyOutput(summary="ax2")

    def test_workflow_task_does_not_require_fields_with_model_defaults(self) -> None:
        # ``kind`` has a model default, so only ``depth`` needs a value.
        builder = Workflow.builder("inner")
        builder.task(
            CreateSurface, config_fields=["depth", "kind"], config_defaults={"depth": 1.0}
        )
        outer = Workflow.builder("outer")
        outer.task(workflow_task(builder.build()))

        assert _run(outer.build()).result == SurfaceOutput(depth=1.0, kind=Kind.TOP)

    def test_workflow_task_takes_map_source_as_input(self) -> None:
        class ItemInput(BaseModel):
            key: str
            value: int
            scale: int

        class Item(Task[ItemInput, NumberOutput]):
            name = "item"

            def run(self, input: ItemInput, ctx: ExecutionContext) -> NumberOutput:
                return NumberOutput(value=input.value * input.scale)

        builder = Workflow.builder("inner")
        builder.map_task(
            Item,
            over="items",
            key_as="key",
            value_as="value",
            config_fields=["scale"],
            config_defaults={"scale": 10},
        )

        outer = Workflow.builder("outer")
        outer.task(workflow_task(builder.build()), name="wrapped", config_fields=["items"])
        job = Job(
            outer.build(),
            EmptyConfig(),
            job_configuration=JobConfiguration({"wrapped": {"items": {"a": 1, "b": 2}}}),
        )
        result: Any = Runner().run(job).result

        assert job.status == JobStatus.COMPLETED, job.error
        assert {key: item.value for key, item in result.root.items()} == {"a": 10, "b": 20}

    def test_missing_config_fields_counts_defaults_after_resolving(self) -> None:
        workflow = _surfaces()
        resolved = workflow.resolve_configuration(JobConfiguration({}))
        assert resolved is not None

        assert missing_config_fields(workflow, resolved) == {
            "top": [],
            "middle": [],
            "base": [],
        }

    def test_describe_reports_defaults(self) -> None:
        tasks = {t["name"]: t for t in describe_workflow(_surfaces())["tasks"]}

        assert tasks["middle"]["config_defaults"] == {"depth": 1200.0}

    def test_definition_exports_defaults_as_inputs(self) -> None:
        builder = Workflow.builder("wf")
        builder.task(
            CreateSurface,
            config_fields=["depth", "kind"],
            config_defaults={"depth": 5.0, "kind": Kind.BASE},
        )

        definition = definition_from_workflow(builder.build(), None, {})

        assert definition["inputs"]["create_surface"] == {"depth": 5.0, "kind": "base"}

    @pytest.mark.filterwarnings("error")
    def test_definition_exports_raw_defaults_as_validated_values(self) -> None:
        builder = Workflow.builder("wf")
        builder.task(
            CreateSurface,
            config_fields=["depth", "kind"],
            config_defaults={"depth": 5, "kind": "base"},
        )

        definition = definition_from_workflow(builder.build(), None, {})

        assert definition["inputs"]["create_surface"] == {"depth": 5.0, "kind": "base"}

    def test_definition_rejects_unexportable_defaults(self) -> None:
        class Opaque:
            pass

        class OpaqueInput(BaseModel, arbitrary_types_allowed=True):
            thing: Opaque

        class UseOpaque(Task[OpaqueInput, NumberOutput]):
            name = "opaque"

            def run(self, input: OpaqueInput, ctx: ExecutionContext) -> NumberOutput:
                return NumberOutput(value=0)

        builder = Workflow.builder("wf")
        builder.task(UseOpaque, config_fields=["thing"], config_defaults={"thing": Opaque()})

        with pytest.raises(DefinitionError):
            definition_from_workflow(builder.build(), None, {})

    def test_definition_exports_nested_models_by_alias(self) -> None:
        class Settings(BaseModel):
            value: int = Field(alias="external_value")

        class SettingsInput(BaseModel):
            settings: Settings

        class UseSettings(Task[SettingsInput, NumberOutput]):
            name = "use_settings"

            def run(self, input: SettingsInput, ctx: ExecutionContext) -> NumberOutput:
                return NumberOutput(value=input.settings.value)

        builder = Workflow.builder("wf")
        builder.task(
            UseSettings,
            config_fields=["settings"],
            config_defaults={"settings": Settings(external_value=7)},
        )
        workflow = builder.build()

        definition = definition_from_workflow(workflow, None, {})

        assert definition["inputs"]["use_settings"] == {"settings": {"external_value": 7}}
        tasks = {t["name"]: t for t in describe_workflow(workflow)["tasks"]}
        assert tasks["use_settings"]["config_defaults"] == {"settings": {"external_value": 7}}

    def test_definition_rejects_defaults_that_reload_differently(self) -> None:
        class SecretInput(BaseModel):
            token: SecretStr

        class UseSecret(Task[SecretInput, NumberOutput]):
            name = "use_secret"

            def run(self, input: SecretInput, ctx: ExecutionContext) -> NumberOutput:
                return NumberOutput(value=0)

        builder = Workflow.builder("wf")
        builder.task(
            UseSecret, config_fields=["token"], config_defaults={"token": SecretStr("hunter2")}
        )

        with pytest.raises(DefinitionError, match="to a different value") as info:
            definition_from_workflow(builder.build(), None, {})
        assert (info.value.task, info.value.field) == ("use_secret", "token")

    def test_definition_rejects_defaults_that_do_not_reload(self) -> None:
        tagged = Annotated[int, PlainSerializer(lambda v: f"#{v}")]

        class TaggedInput(BaseModel):
            value: tagged  # type: ignore[valid-type]

        class UseTagged(Task[TaggedInput, NumberOutput]):
            name = "use_tagged"

            def run(self, input: TaggedInput, ctx: ExecutionContext) -> NumberOutput:
                return NumberOutput(value=input.value)

        builder = Workflow.builder("wf")
        builder.task(UseTagged, config_fields=["value"], config_defaults={"value": 7})

        with pytest.raises(DefinitionError, match="does not reload from its export") as info:
            definition_from_workflow(builder.build(), None, {})
        assert (info.value.task, info.value.field) == ("use_tagged", "value")

    def test_definition_exports_json_fields_as_json_text(self) -> None:
        class Settings(BaseModel):
            values: Json[list[int]]

        class SettingsInput(BaseModel):
            settings: Settings

        class UseJson(Task[SettingsInput, NumberOutput]):
            name = "use_json"

            def run(self, input: SettingsInput, ctx: ExecutionContext) -> NumberOutput:
                return NumberOutput(value=len(input.settings.values))

        builder = Workflow.builder("wf")
        builder.task(
            UseJson,
            config_fields=["settings"],
            config_defaults={"settings": Settings(values="[1, 2]")},  # type: ignore[arg-type]
        )

        definition = definition_from_workflow(builder.build(), None, {})

        assert definition["inputs"]["use_json"] == {"settings": {"values": "[1,2]"}}
