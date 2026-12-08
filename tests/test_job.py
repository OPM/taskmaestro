"""Tests for Job creation and validation."""

from __future__ import annotations

import pytest
from pydantic import BaseModel, RootModel

from taskmaestro import (
    EmptyConfig,
    ExecutionContext,
    Job,
    JobConfiguration,
    JobStatus,
    Runner,
    Task,
    Workflow,
    WorkflowDefinitionError,
)
from tests.conftest import (
    AddOne,
    AddOneB,
    ConfigOnlyTask,
    Double,
    FanInTask,
    FanInWithConfigTask,
    MergeTask,
    NumberInput,
    NumberOutput,
)


class TestJobCreation:
    def test_valid_creation(self) -> None:
        wf = Workflow(name="test", tasks=[AddOne, Double])
        job = Job(workflow=wf, config=NumberInput(value=5))
        assert job.status == JobStatus.PENDING
        assert job.config.value == 5

    def test_initial_state(self) -> None:
        wf = Workflow(name="test", tasks=[AddOne, Double])
        job = Job(workflow=wf, config=NumberInput(value=1))
        assert job.result is None
        assert job.error is None
        assert job.exception is None
        assert job.failed_task is None
        assert job.started_at is None
        assert job.completed_at is None
        assert job.task_results == []

    def test_root_task_type_mismatch(self) -> None:
        wf = Workflow(name="test", tasks=[AddOne, Double])
        with pytest.raises(WorkflowDefinitionError, match="Root task"):
            Job(workflow=wf, config=NumberOutput(value=5))

    def test_multiple_root_tasks_valid(self) -> None:
        wf = (
            Workflow.builder(name="multi_root")
            .add_task(AddOne)
            .add_task(AddOneB)
            .add_task(FanInTask, depends_on={"a": AddOne, "b": AddOneB})
            .build()
        )
        job = Job(workflow=wf, config=NumberInput(value=3))
        assert job.status == JobStatus.PENDING

    def test_multiple_root_tasks_type_mismatch(self) -> None:
        wf = (
            Workflow.builder(name="multi_root")
            .add_task(AddOne)
            .add_task(AddOneB)
            .add_task(FanInTask, depends_on={"a": AddOne, "b": AddOneB})
            .build()
        )
        with pytest.raises(WorkflowDefinitionError, match="Root task"):
            Job(workflow=wf, config=NumberOutput(value=3))

    def test_config_retained(self) -> None:
        wf = Workflow(name="test", tasks=[AddOne, Double])
        config = NumberInput(value=42)
        job = Job(workflow=wf, config=config)
        assert job.config is config


class TestJobConfiguration:
    def test_creation(self) -> None:
        jc = JobConfiguration({"task_a": {"x": 1, "y": "hello"}})
        assert jc.get_config_for_task("task_a") == {"x": 1, "y": "hello"}

    def test_configured_tasks(self) -> None:
        jc = JobConfiguration({"a": {"x": 1}, "b": {"y": 2}})
        assert jc.configured_tasks() == {"a", "b"}

    def test_config_fields_for_task(self) -> None:
        jc = JobConfiguration({"a": {"x": 1, "y": 2}})
        assert jc.config_fields_for_task("a") == {"x", "y"}

    def test_missing_task_returns_empty(self) -> None:
        jc = JobConfiguration({"a": {"x": 1}})
        assert jc.get_config_for_task("missing") == {}
        assert jc.config_fields_for_task("missing") == set()

    def test_get_config_returns_copy(self) -> None:
        jc = JobConfiguration({"a": {"x": 1}})
        d = jc.get_config_for_task("a")
        d["x"] = 999
        assert jc.get_config_for_task("a") == {"x": 1}


class TestEmptyConfig:
    def test_empty_config_is_basemodel(self) -> None:
        ec = EmptyConfig()
        assert ec.model_dump() == {}


class TestJobWithConfiguration:
    def test_root_task_with_config_fields_skips_validation(self) -> None:
        """Root tasks with config_fields should not be validated against job.config."""
        wf = (
            Workflow.builder(name="cfg")
            .add_task(ConfigOnlyTask, config_fields=["path", "count"])
            .build()
        )
        jc = JobConfiguration({"config_only_task": {"path": "/tmp", "count": 3}})
        job = Job(workflow=wf, config=EmptyConfig(), job_configuration=jc)
        assert job.status == JobStatus.PENDING

    def test_missing_declared_configuration_is_rejected(self) -> None:
        workflow = (
            Workflow.builder(name="cfg")
            .add_task(ConfigOnlyTask, config_fields=["path", "count"])
            .build()
        )

        with pytest.raises(WorkflowDefinitionError, match="missing configuration fields"):
            Job(workflow=workflow, config=EmptyConfig())

    def test_missing_configuration_on_dependent_task_is_rejected(self) -> None:
        """Dependent tasks' config fields are checked too, not only roots'."""
        workflow = (
            Workflow.builder(name="cfg")
            .add_task(AddOne)
            .add_task(MergeTask, depends_on=AddOne, config_fields=["label"])
            .build()
        )

        with pytest.raises(
            WorkflowDefinitionError,
            match=r"Task 'merge_task' is missing configuration fields \['label'\]",
        ):
            Job(workflow=workflow, config=NumberInput(value=1))
        with pytest.raises(WorkflowDefinitionError, match="missing configuration fields"):
            Job(
                workflow=workflow,
                config=NumberInput(value=1),
                job_configuration=JobConfiguration({"merge_task": {}}),
            )

    def test_missing_configuration_on_fan_in_task_is_rejected(self) -> None:
        workflow = (
            Workflow.builder(name="cfg")
            .add_task(AddOne)
            .add_task(FanInWithConfigTask, depends_on={"a": AddOne}, config_fields=["extra"])
            .build()
        )

        with pytest.raises(
            WorkflowDefinitionError, match=r"missing configuration fields \['extra'\]"
        ):
            Job(workflow=workflow, config=NumberInput(value=1))

    def test_job_configuration_stored(self) -> None:
        wf = (
            Workflow.builder(name="cfg")
            .add_task(ConfigOnlyTask, config_fields=["path", "count"])
            .build()
        )
        jc = JobConfiguration({"config_only_task": {"path": "/tmp", "count": 3}})
        job = Job(workflow=wf, config=EmptyConfig(), job_configuration=jc)
        assert job.job_configuration is jc

    def test_no_job_configuration_default(self) -> None:
        wf = Workflow(name="test", tasks=[AddOne, Double])
        job = Job(workflow=wf, config=NumberInput(value=5))
        assert job.job_configuration is None


class _OptionalInput(BaseModel):
    path: str
    note: str | None = None


class _OptionalTask(Task[_OptionalInput, NumberOutput]):
    name = "optional_task"

    def run(self, input: _OptionalInput, ctx: ExecutionContext) -> NumberOutput:
        return NumberOutput(value=0 if input.note is None else len(input.note))


class _AllOptionalInput(BaseModel):
    note: str | None = None


class _StrDefaultInput(BaseModel):
    value: int = 42


class _AllOptionalTask(Task[_AllOptionalInput, NumberOutput]):
    name = "all_optional_task"

    def run(self, input: _AllOptionalInput, ctx: ExecutionContext) -> NumberOutput:
        return NumberOutput(value=0 if input.note is None else len(input.note))


class TestOptionalConfigFields:
    def _workflow(self) -> Workflow:
        return (
            Workflow.builder(name="opt")
            .add_task(_OptionalTask, config_fields=["path", "note"])
            .build()
        )

    def test_field_with_default_may_be_omitted(self) -> None:
        job = Job(
            workflow=self._workflow(),
            config=EmptyConfig(),
            job_configuration=JobConfiguration({"optional_task": {"path": "a"}}),
        )
        Runner().run(job)
        assert job.status == JobStatus.COMPLETED
        assert job.result == NumberOutput(value=0)

    def test_all_optional_root_omitted_uses_defaults(self) -> None:
        workflow = (
            Workflow.builder(name="opt").add_task(_AllOptionalTask, config_fields=["note"]).build()
        )
        job = Job(
            workflow=workflow,
            config=EmptyConfig(),
            job_configuration=JobConfiguration({}),
        )
        Runner().run(job)
        assert job.status == JobStatus.COMPLETED
        assert job.result == NumberOutput(value=0)

    def test_all_optional_root_without_config_fields_uses_defaults(self) -> None:
        workflow = Workflow.builder(name="opt").add_task(_AllOptionalTask).build()
        job = Job(workflow=workflow, config=EmptyConfig())
        Runner().run(job)
        assert job.status == JobStatus.COMPLETED
        assert job.result == NumberOutput(value=0)

    def test_supplied_value_overrides_default(self) -> None:
        job = Job(
            workflow=self._workflow(),
            config=EmptyConfig(),
            job_configuration=JobConfiguration({"optional_task": {"path": "a", "note": "abc"}}),
        )
        Runner().run(job)
        assert job.result == NumberOutput(value=3)

    def test_required_field_still_rejected(self) -> None:
        with pytest.raises(
            WorkflowDefinitionError, match=r"missing configuration fields \['path'\]"
        ):
            Job(
                workflow=self._workflow(),
                config=EmptyConfig(),
                job_configuration=JobConfiguration({"optional_task": {"note": "x"}}),
            )

    def test_wrong_config_type_still_rejected_for_all_optional_root(self) -> None:
        workflow = Workflow.builder(name="opt").add_task(_AllOptionalTask).build()
        with pytest.raises(WorkflowDefinitionError, match="expects input type"):
            Job(workflow=workflow, config=NumberInput(value=1))  # type: ignore[arg-type]

    def test_omitted_config_field_ignores_upstream_value(self) -> None:
        class Up(Task[NumberInput, _AllOptionalInput]):
            name = "up"

            def run(self, input: NumberInput, ctx: ExecutionContext) -> _AllOptionalInput:
                return _AllOptionalInput(note="upstream")

        workflow = (
            Workflow.builder(name="opt")
            .add_task(Up)
            .add_task(_AllOptionalTask, depends_on=Up, config_fields=["note"])
            .build()
        )
        job = Job(
            workflow=workflow,
            config=NumberInput(value=1),
            job_configuration=JobConfiguration({}),
        )
        Runner().run(job)
        assert job.status == JobStatus.COMPLETED
        assert job.result == NumberOutput(value=0)

    def test_config_field_skips_upstream_type_check(self) -> None:
        class StrOutput(BaseModel):
            value: str

        class Up(Task[NumberInput, StrOutput]):
            name = "up"

            def run(self, input: NumberInput, ctx: ExecutionContext) -> StrOutput:
                return StrOutput(value="x")

        class Down(Task[_StrDefaultInput, NumberOutput]):
            name = "down"

            def run(self, input: _StrDefaultInput, ctx: ExecutionContext) -> NumberOutput:
                return NumberOutput(value=input.value)

        Workflow.builder(name="opt").add_task(Up).add_task(
            Down, depends_on=Up, config_fields=["value"]
        ).build()


class _NoteSource(Task[NumberInput, _AllOptionalInput]):
    name = "up"

    def run(self, input: NumberInput, ctx: ExecutionContext) -> _AllOptionalInput:
        return _AllOptionalInput(note="upstream")


class TestConfigFieldPrecedence:
    def test_named_dependency_on_config_field_uses_default_when_omitted(self) -> None:
        workflow = (
            Workflow.builder(name="opt")
            .add_task(_NoteSource)
            .add_task(
                _AllOptionalTask,
                depends_on={"note": ("up", "note")},
                config_fields=["note"],
            )
            .build()
        )
        job = Job(
            workflow=workflow,
            config=NumberInput(value=1),
            job_configuration=JobConfiguration({}),
        )
        Runner().run(job)
        assert job.status == JobStatus.COMPLETED
        assert job.result == NumberOutput(value=0)

    def test_named_dependency_on_root_model_uses_default_when_omitted(self) -> None:
        class Numbers(RootModel[list[int]]):
            root: list[int] = [7]

        class Sum(Task[Numbers, NumberOutput]):
            name = "sum"

            def run(self, input: Numbers, ctx: ExecutionContext) -> NumberOutput:
                return NumberOutput(value=sum(input.root))

        workflow = (
            Workflow.builder(name="opt")
            .add_task(_NoteSource)
            .add_task(Sum, depends_on={"root": ("up", "note")}, config_fields=["root"])
            .build()
        )
        job = Job(
            workflow=workflow,
            config=NumberInput(value=1),
            job_configuration=JobConfiguration({}),
        )
        Runner().run(job)
        assert job.result == NumberOutput(value=7)

    def test_dependent_root_model_uses_default_when_omitted(self) -> None:
        class Numbers(RootModel[list[int]]):
            root: list[int] = [7]

        class Sum(Task[Numbers, NumberOutput]):
            name = "sum"

            def run(self, input: Numbers, ctx: ExecutionContext) -> NumberOutput:
                return NumberOutput(value=sum(input.root))

        workflow = (
            Workflow.builder(name="opt")
            .add_task(_NoteSource)
            .add_task(Sum, depends_on=_NoteSource, config_fields=["root"])
            .build()
        )
        job = Job(
            workflow=workflow,
            config=NumberInput(value=1),
            job_configuration=JobConfiguration({}),
        )
        Runner().run(job)
        assert job.result == NumberOutput(value=7)
