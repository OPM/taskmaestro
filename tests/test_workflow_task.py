"""Tests for the workflow_task factory function."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import AliasChoices, AliasPath, BaseModel, Field, ValidationError, create_model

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
    introspection,
    workflow_task,
)
from taskmaestro.hooks.base import BaseHook
from taskmaestro.task import get_input_type, get_output_type
from taskmaestro.workflow import root_input
from tests.conftest import (
    AddOne,
    Counter,
    CounterRef,
    Double,
    NumberOutput,
    OpenCounter,
    OtherStep,
    Step,
)

# --- Models ---


class InnerInput(BaseModel):
    value: int


class InnerMid(BaseModel):
    value: int


class InnerOutput(BaseModel):
    result: int


class StringResult(BaseModel):
    text: str


# --- Tasks ---


class InnerAdd(Task[InnerInput, InnerMid]):
    name = "inner_add"

    def run(self, input: InnerInput, ctx: ExecutionContext) -> InnerMid:
        return InnerMid(value=input.value + 1)


class InnerDouble(Task[InnerMid, InnerOutput]):
    name = "inner_double"

    def run(self, input: InnerMid, ctx: ExecutionContext) -> InnerOutput:
        return InnerOutput(result=input.value * 2)


class InnerFailing(Task[InnerInput, InnerOutput]):
    name = "inner_failing"

    def run(self, input: InnerInput, ctx: ExecutionContext) -> InnerOutput:
        raise ValueError("inner task broke")


class UpstreamTask(Task[InnerInput, InnerInput]):
    name = "upstream"

    def run(self, input: InnerInput, ctx: ExecutionContext) -> InnerInput:
        return InnerInput(value=input.value + 10)


class DownstreamTask(Task[InnerOutput, StringResult]):
    name = "downstream"

    def run(self, input: InnerOutput, ctx: ExecutionContext) -> StringResult:
        return StringResult(text=str(input.result))


class ServiceReader(Task[InnerInput, InnerOutput]):
    name = "service_reader"

    def run(self, input: InnerInput, ctx: ExecutionContext) -> InnerOutput:
        multiplier = ctx.resolve("multiplier")
        return InnerOutput(result=input.value * multiplier)


# --- DAG inner workflow tasks ---


class BranchA(Task[InnerInput, InnerMid]):
    name = "branch_a"

    def run(self, input: InnerInput, ctx: ExecutionContext) -> InnerMid:
        return InnerMid(value=input.value + 1)


class BranchB(Task[InnerInput, InnerMid]):
    name = "branch_b"

    def run(self, input: InnerInput, ctx: ExecutionContext) -> InnerMid:
        return InnerMid(value=input.value * 2)


class FanInInput(BaseModel):
    a: InnerMid
    b: InnerMid


class MergeTask(Task[FanInInput, InnerOutput]):
    name = "merge"

    def run(self, input: FanInInput, ctx: ExecutionContext) -> InnerOutput:
        return InnerOutput(result=input.a.value + input.b.value)


# --- Config-fields tasks ---


class ConfigInput(BaseModel):
    value: int
    label: str


class ConfigTask(Task[ConfigInput, InnerOutput]):
    name = "config_task"

    def run(self, input: ConfigInput, ctx: ExecutionContext) -> InnerOutput:
        return InnerOutput(result=input.value + len(input.label))


# --- Recording hook ---


class RecordingHook(BaseHook):
    def __init__(self) -> None:
        self.events: list[str] = []

    def on_job_start(self, job: Job[Any]) -> None:
        self.events.append("job_start")

    def on_job_complete(self, job: Job[Any]) -> None:
        self.events.append("job_complete")

    def on_job_fail(self, job: Job[Any]) -> None:
        self.events.append("job_fail")

    def on_task_start(self, job: Job[Any], task: Task[Any, Any]) -> None:
        self.events.append(f"task_start:{task.name}")

    def on_task_complete(self, job: Job[Any], task: Task[Any, Any], output: BaseModel) -> None:
        self.events.append(f"task_complete:{task.name}")

    def on_task_fail(self, job: Job[Any], task: Task[Any, Any], error: Exception) -> None:
        self.events.append(f"task_fail:{task.name}")


# ============================================================
# TestBasicWorkflowTask
# ============================================================


class TestBasicWorkflowTask:
    def test_type_derivation(self) -> None:
        inner_wf = Workflow("inner", tasks=[InnerAdd, InnerDouble])
        WrappedTask = workflow_task(inner_wf)

        assert get_input_type(WrappedTask) is InnerInput
        assert get_output_type(WrappedTask) is InnerOutput

    def test_default_name(self) -> None:
        inner_wf = Workflow("my_pipeline", tasks=[InnerAdd, InnerDouble])
        WrappedTask = workflow_task(inner_wf)

        assert WrappedTask.name == "my_pipeline"

    def test_custom_name(self) -> None:
        inner_wf = Workflow("inner", tasks=[InnerAdd, InnerDouble])
        WrappedTask = workflow_task(inner_wf, name="custom_sub")

        assert WrappedTask.name == "custom_sub"

    def test_class_name(self) -> None:
        inner_wf = Workflow("inner", tasks=[InnerAdd, InnerDouble])
        WrappedTask = workflow_task(inner_wf, name="sub_pipe")

        assert WrappedTask.__name__ == "WorkflowTask_sub_pipe"
        assert WrappedTask.__qualname__ == "WorkflowTask_sub_pipe"

    def test_execution(self) -> None:
        inner_wf = Workflow("inner", tasks=[InnerAdd, InnerDouble])
        WrappedTask = workflow_task(inner_wf)

        ctx = ExecutionContext()

        # Run the wrapper task directly
        task_instance = WrappedTask()
        result = task_instance.run(InnerInput(value=5), ctx)
        # (5 + 1) * 2 = 12
        assert result.result == 12


# ============================================================
# TestWorkflowAsTask
# ============================================================


class TestWorkflowAsTask:
    def test_infers_boundary_types(self) -> None:
        inner_wf = Workflow("inner", tasks=[InnerAdd, InnerDouble])

        WrappedTask = inner_wf.as_task(name="nested")

        assert WrappedTask.name == "nested"
        assert get_input_type(WrappedTask) is InnerInput
        assert get_output_type(WrappedTask) is InnerOutput

    def test_runs_inside_outer_workflow(self) -> None:
        inner_wf = Workflow("inner", tasks=[InnerAdd, InnerDouble])
        Nested = inner_wf.as_task()
        outer_wf = (
            Workflow.builder("outer")
            .add_task(Nested)
            .add_task(DownstreamTask, depends_on=Nested)
            .build()
        )

        result = Runner().run(Job(outer_wf, InnerInput(value=4)))

        assert result.status == JobStatus.COMPLETED
        assert result.result == StringResult(text="10")


# ============================================================
# TestWorkflowTaskInOuterWorkflow
# ============================================================


class TestWorkflowTaskInOuterWorkflow:
    def test_linear_chain(self) -> None:
        """upstream -> workflow_task -> downstream in a linear outer workflow."""
        inner_wf = Workflow("inner", tasks=[InnerAdd, InnerDouble])
        SubTask = workflow_task(inner_wf, name="sub_pipeline")

        outer_wf = (
            Workflow.builder("outer")
            .add_task(UpstreamTask)
            .add_task(SubTask, depends_on=UpstreamTask)
            .add_task(DownstreamTask, depends_on=SubTask)
            .build()
        )

        job = Job(outer_wf, InnerInput(value=3))
        result = Runner().run(job, ctx=ExecutionContext())

        assert result.status == JobStatus.COMPLETED
        # upstream: 3+10=13, inner_add: 13+1=14, inner_double: 14*2=28
        assert result.result.text == "28"  # type: ignore[union-attr]

    def test_dag_inner_workflow_multiple_roots_rejected(self) -> None:
        """Inner DAG with multiple roots is rejected by workflow_task."""
        inner_wf = (
            Workflow.builder("inner_dag")
            .add_task(BranchA)
            .add_task(BranchB)
            .add_task(
                MergeTask,
                depends_on={"a": BranchA, "b": BranchB},
            )
            .build()
        )
        with pytest.raises(WorkflowDefinitionError, match="multiple root tasks"):
            workflow_task(inner_wf)

    def test_single_root_dag(self) -> None:
        """Inner DAG with a single root (linear start, then fan-out/in)."""
        inner_wf = (
            Workflow.builder("inner_single_root")
            .add_task(InnerAdd)
            .add_task(InnerDouble, depends_on=InnerAdd)
            .build()
        )
        SubTask = workflow_task(inner_wf, name="dag_sub")

        outer_wf = (
            Workflow.builder("outer")
            .add_task(UpstreamTask)
            .add_task(SubTask, depends_on=UpstreamTask)
            .add_task(DownstreamTask, depends_on=SubTask)
            .build()
        )
        job = Job(outer_wf, InnerInput(value=2))
        result = Runner().run(job, ctx=ExecutionContext())
        assert result.status == JobStatus.COMPLETED
        # upstream: 2+10=12, inner_add: 12+1=13, inner_double: 13*2=26
        assert result.result.text == "26"  # type: ignore[union-attr]

    def test_type_validation_in_outer(self) -> None:
        """Outer workflow type validation catches mismatched types."""
        inner_wf = Workflow("inner", tasks=[InnerAdd, InnerDouble])
        SubTask = workflow_task(inner_wf, name="sub")

        # SubTask expects InnerInput, but DownstreamTask outputs StringResult
        with pytest.raises(WorkflowDefinitionError, match="Type mismatch"):
            (
                Workflow.builder("bad_outer")
                .add_task(DownstreamTask)
                .add_task(SubTask, depends_on=DownstreamTask)
                .build()
            )


# ============================================================
# TestErrorPropagation
# ============================================================


class TestErrorPropagation:
    def test_inner_failure_surfaces(self) -> None:
        """Inner workflow failure becomes outer task failure with inner details."""
        inner_wf = Workflow("failing_inner", tasks=[InnerFailing])
        SubTask = workflow_task(inner_wf, name="fail_sub")

        outer_wf = Workflow.builder("outer").add_task(SubTask).build()
        job = Job(outer_wf, InnerInput(value=1))
        result = Runner().run(job, ctx=ExecutionContext())

        assert result.status == JobStatus.FAILED
        assert result.failed_task == "fail_sub"
        assert "inner_failing" in result.error  # type: ignore[operator]
        assert "inner task broke" in result.error  # type: ignore[operator]

    def test_inner_failure_is_workflow_task_error_with_chain(self) -> None:
        """The outer job keeps a WorkflowTaskError carrying the inner Job and cause."""
        from taskmaestro import TaskExecutionError, WorkflowTaskError

        inner_wf = Workflow("failing_inner", tasks=[InnerFailing])
        SubTask = workflow_task(inner_wf, name="fail_sub")
        outer_wf = Workflow.builder("outer").add_task(SubTask).build()
        job = Job(outer_wf, InnerInput(value=1))
        result = Runner().run(job, ctx=ExecutionContext())

        exc = result.exception
        assert isinstance(exc, WorkflowTaskError)
        assert isinstance(exc, TaskExecutionError)
        assert exc.workflow_name == "failing_inner"
        assert str(exc) == (
            "Inner workflow 'failing_inner' failed at task 'inner_failing': inner task broke"
        )

        # Original exception is chained, not flattened to a string.
        assert isinstance(exc.__cause__, ValueError)
        assert str(exc.__cause__) == "inner task broke"

        # The inner Job is preserved for post-mortem inspection.
        inner = exc.inner_job
        assert inner.status == JobStatus.FAILED
        assert inner.failed_task == "inner_failing"
        assert inner.exception is exc.__cause__
        assert [(r.task_name, r.status.value) for r in inner.task_results] == [
            ("inner_failing", "failed")
        ]

    def test_nested_failure_chains_through_two_levels(self) -> None:
        """Errors from a doubly-nested workflow remain walkable via __cause__."""
        from taskmaestro import WorkflowTaskError

        leaf_wf = Workflow("leaf", tasks=[InnerFailing])
        LeafTask = workflow_task(leaf_wf, name="leaf_task")
        mid_wf = Workflow.builder("mid").add_task(LeafTask).build()
        MidTask = workflow_task(mid_wf, name="mid_task")
        outer_wf = Workflow.builder("outer").add_task(MidTask).build()

        result = Runner().run(Job(outer_wf, InnerInput(value=1)), ctx=ExecutionContext())

        outer_exc = result.exception
        assert isinstance(outer_exc, WorkflowTaskError)
        assert outer_exc.workflow_name == "mid"
        mid_exc = outer_exc.__cause__
        assert isinstance(mid_exc, WorkflowTaskError)
        assert mid_exc.workflow_name == "leaf"
        assert isinstance(mid_exc.__cause__, ValueError)


# ============================================================
# TestContextSharing
# ============================================================


class TestContextSharing:
    def test_shared_context(self) -> None:
        """Inner tasks can access services from the shared ExecutionContext."""
        inner_wf = Workflow("ctx_inner", tasks=[ServiceReader])
        SubTask = workflow_task(inner_wf, name="ctx_sub")

        outer_wf = Workflow.builder("outer").add_task(SubTask).build()
        ctx = ExecutionContext()
        ctx.register("multiplier", 7)

        job = Job(outer_wf, InnerInput(value=3))
        result = Runner().run(job, ctx=ctx)

        assert result.status == JobStatus.COMPLETED
        assert result.result.result == 21  # type: ignore[union-attr]


# ============================================================
# TestOpaqueBoundary
# ============================================================


class TestOpaqueBoundary:
    def test_outer_sees_only_wrapper_events(self) -> None:
        """Outer RecordingHook sees only wrapper task events, not inner tasks."""
        inner_wf = Workflow("inner", tasks=[InnerAdd, InnerDouble])
        SubTask = workflow_task(inner_wf, name="sub")

        outer_wf = (
            Workflow.builder("outer")
            .add_task(UpstreamTask)
            .add_task(SubTask, depends_on=UpstreamTask)
            .build()
        )

        hook = RecordingHook()
        job = Job(outer_wf, InnerInput(value=1))
        Runner(hooks=[hook]).run(job, ctx=ExecutionContext())

        # Outer runner should see: job_start, task_start:upstream,
        # task_complete:upstream, task_start:sub, task_complete:sub,
        # job_complete
        task_events = [e for e in hook.events if e.startswith("task_")]
        assert task_events == [
            "task_start:upstream",
            "task_complete:upstream",
            "task_start:sub",
            "task_complete:sub",
        ]
        # No inner task names visible
        assert not any("inner_add" in e for e in hook.events)
        assert not any("inner_double" in e for e in hook.events)

    def test_single_task_result(self) -> None:
        """Outer job has a single TaskResult for the wrapper task."""
        inner_wf = Workflow("inner", tasks=[InnerAdd, InnerDouble])
        SubTask = workflow_task(inner_wf, name="sub")

        outer_wf = Workflow.builder("outer").add_task(SubTask).build()
        job = Job(outer_wf, InnerInput(value=5))
        result = Runner().run(job, ctx=ExecutionContext())

        assert result.status == JobStatus.COMPLETED
        assert len(result.task_results) == 1
        assert result.task_results[0].task_name == "sub"


# ============================================================
# TestValidation
# ============================================================


class TestValidation:
    def test_multiple_roots_rejected(self) -> None:
        """Inner workflow with multiple root tasks (no config_fields) is rejected."""
        inner_wf = (
            Workflow.builder("multi_root")
            .add_task(BranchA)
            .add_task(BranchB)
            .add_task(MergeTask, depends_on={"a": BranchA, "b": BranchB})
            .build()
        )
        with pytest.raises(WorkflowDefinitionError, match="multiple root tasks"):
            workflow_task(inner_wf)

    def test_root_config_without_values_is_the_input(self) -> None:
        """An inner workflow with only configured roots takes their config as input."""
        inner_wf = (
            Workflow.builder("no_roots")
            .add_task(ConfigTask, config_fields=["value", "label"])
            .build()
        )
        input_type = get_input_type(workflow_task(inner_wf))
        assert set(input_type.model_fields) == {"value", "label"}

    def test_root_with_config_fields_excluded(self) -> None:
        """Root tasks with config_fields are excluded from root detection."""
        # ConfigTask has config_fields (excluded), InnerAdd is the only valid root
        inner_wf = (
            Workflow.builder("mixed_roots", result_task=InnerDouble)
            .add_task(ConfigTask, config_fields=["value", "label"])
            .add_task(InnerAdd)
            .add_task(InnerDouble, depends_on=InnerAdd)
            .build()
        )
        # Should succeed: only InnerAdd is a valid root
        SubTask = workflow_task(
            inner_wf,
            name="mixed_sub",
            job_configuration=JobConfiguration({"config_task": {"value": 1, "label": "x"}}),
        )
        input_type = get_input_type(SubTask)
        assert set(input_type.model_fields) == {"value", "config_task_value", "label"}
        assert input_type.model_json_schema()["required"] == ["value"]
        # The input of the root alone is still accepted.
        outer = Workflow.builder("outer").add_task(SubTask).build()
        assert outer.run(InnerInput(value=1)).status == JobStatus.COMPLETED


# ============================================================
# TestJobConfiguration
# ============================================================


class TestJobConfiguration:
    def test_inner_config_fields(self) -> None:
        """Inner tasks with config_fields work when job_configuration is provided."""
        inner_wf = (
            Workflow.builder("cfg_inner")
            .add_task(InnerAdd)
            .add_task(
                ConfigTask,
                depends_on=InnerAdd,
                config_fields=["label"],
            )
            .build()
        )

        jc = JobConfiguration({"config_task": {"label": "hello"}})
        SubTask = workflow_task(inner_wf, name="cfg_sub", job_configuration=jc)

        outer_wf = Workflow.builder("outer").add_task(SubTask).build()
        job = Job(outer_wf, InnerInput(value=3))
        result = Runner().run(job, ctx=ExecutionContext())

        assert result.status == JobStatus.COMPLETED
        # InnerAdd: 3+1=4 -> value=4, label="hello" -> 4 + len("hello") = 9
        assert result.result.result == 9  # type: ignore[union-attr]


# ============================================================
# TestWorkflowInputs
# ============================================================


class OptionalValue(BaseModel):
    value: int = 0


class OptionalRoot(Task[OptionalValue, InnerOutput]):
    name = "optional_root"

    def run(self, input: OptionalValue, ctx: ExecutionContext) -> InnerOutput:
        return InnerOutput(result=input.value)


class RequiredRoot(Task[InnerInput, InnerOutput]):
    name = "required_root"

    def run(self, input: InnerInput, ctx: ExecutionContext) -> InnerOutput:
        return InnerOutput(result=input.value)


class OptionalText(BaseModel):
    value: str = ""


class TextRoot(Task[OptionalText, InnerOutput]):
    """A root whose ``value`` is text, where :class:`OptionalRoot` has a number."""

    name = "text_root"

    def run(self, input: OptionalText, ctx: ExecutionContext) -> InnerOutput:
        return InnerOutput(result=len(input.value))


def _roots_with_clashing_types() -> Workflow:
    builder = Workflow.builder("roots", result_task="number")
    builder.task(OptionalRoot, name="number")
    builder.task(TextRoot, name="text")
    return builder.build()


class TagsInput(BaseModel):
    tags: list[str] = Field(default_factory=list)


class Tags(Task[TagsInput, StringResult]):
    name = "tags"

    def run(self, input: TagsInput, ctx: ExecutionContext) -> StringResult:
        return StringResult(text=",".join(input.tags))


class FirstValueInput(BaseModel):
    first_value: int


class FirstValue(Task[FirstValueInput, InnerOutput]):
    name = "first_value"

    def run(self, input: FirstValueInput, ctx: ExecutionContext) -> InnerOutput:
        return InnerOutput(result=input.first_value)


class TestWorkflowInputs:
    def test_a_required_root_field_wins_over_an_optional_one(self) -> None:
        # Two roots take the same job input; it is required if either needs it.
        for first, second in ((OptionalRoot, RequiredRoot), (RequiredRoot, OptionalRoot)):
            builder = Workflow.builder("roots", result_task="a")
            builder.task(first, name="a")
            builder.task(second, name="b")

            inputs = builder.build().workflow_inputs()

            assert list(inputs.fields) == ["value"]
            assert inputs.fields["value"].is_required()

    def test_roots_whose_inputs_share_a_name_with_another_type_still_run(self) -> None:
        # Each legacy root gets its own input, so nothing is merged.
        workflow = _roots_with_clashing_types()

        job = Runner().run(Job(workflow, EmptyConfig()))

        assert job.status == JobStatus.COMPLETED, job.error
        assert job.result == InnerOutput(result=0)

    def test_clashing_types_cannot_be_merged_into_one_input(self) -> None:
        inputs = _roots_with_clashing_types().workflow_inputs()

        assert inputs.conflict is not None
        assert list(inputs.fields) == ["value"]
        with pytest.raises(WorkflowDefinitionError) as excinfo:
            inputs.input_type(_roots_with_clashing_types())
        assert str(excinfo.value) == (
            "Workflow input 'value' is int for task 'number' but str for task 'text'"
        )
        assert excinfo.value.task_name == "text"
        assert excinfo.value.fields == ["value"]

    def test_a_job_with_object_inputs_of_clashing_types_is_rejected(self) -> None:
        # Both `counter` inputs would come from the one job input.
        builder = Workflow.builder("counters", result_task="step")
        builder.task(Step, name="step", config_fields=["value"])
        builder.task(OtherStep, name="other_step", config_fields=["value"])
        config = JobConfiguration({"step": {"value": 1}, "other_step": {"value": 2}})

        with pytest.raises(
            WorkflowDefinitionError,
            match="'counter' is CounterRef for task 'step' but OtherCounterRef",
        ):
            Job(builder.build(), EmptyConfig(), job_configuration=config)

    def test_roots_with_clashing_types_can_be_described(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        workflow = _roots_with_clashing_types()
        monkeypatch.setattr(introspection, "registered_workflow", lambda name: workflow)
        # With an input the description checks it as a job would.
        input_path = tmp_path / "input.yaml"
        input_path.write_text("{}\n")

        description = introspection.describe_registered_workflow("roots", input_path)

        assert [task["name"] for task in description["tasks"]] == ["number", "text"]
        assert [task["missing_config_fields"] for task in description["tasks"]] == [[], []]

    def test_a_workflow_without_inputs_has_no_input_type(self) -> None:
        workflow = Workflow.builder("opens").add_task(OpenCounter).build()

        assert workflow.workflow_inputs().input_type(workflow) is None
        assert get_input_type(workflow_task(workflow)).__name__ == "EmptyConfig"

    def test_a_default_factory_is_kept_for_an_input_without_value(self) -> None:
        builder = Workflow.builder("tagged")
        builder.task(Tags, name="tags", config_fields=["tags"])
        Wrapped = workflow_task(builder.build())

        field = get_input_type(Wrapped).model_fields["tags"]
        assert field.default_factory is list
        result = Wrapped().run(get_input_type(Wrapped)(), ExecutionContext())
        assert result == StringResult(text="")

    def test_an_object_with_a_value_in_the_inner_workflow_stays_fixed(self) -> None:
        builder = Workflow.builder("stepped")
        builder.task(Step, name="step", config_fields=["counter", "value"])
        config = JobConfiguration(
            {"step": {"counter": CounterRef(value=Counter(step=10)), "value": 1}}
        )
        Wrapped = workflow_task(builder.build(), job_configuration=config)

        assert list(get_input_type(Wrapped).model_fields) == ["value"]
        result = Wrapped().run(get_input_type(Wrapped)(value=5), ExecutionContext())
        assert result.value == 15

    def test_a_prefixed_name_that_is_taken_is_rejected_when_required(self) -> None:
        # `first.value` and `other.value` become `first_value` and `other_value`,
        # but `first_value` is a field of another task.
        builder = Workflow.builder("clash", result_task="first")
        builder.task(InnerAdd, name="first", config_fields=["value"])
        builder.task(InnerAdd, name="other", config_fields=["value"])
        builder.task(FirstValue, name="named", config_fields=["first_value"])
        workflow = builder.build()

        with pytest.raises(
            WorkflowDefinitionError, match=r"'first_value' for 'named\.first_value'"
        ):
            workflow.workflow_inputs()

        # A field with a value keeps it instead of becoming an input.
        config = JobConfiguration({"first": {"value": 1}})
        inputs = workflow.workflow_inputs(config)
        assert inputs.config_inputs == {
            "other_value": ("other", "value"),
            "first_value": ("named", "first_value"),
        }


class TestMergedWorkflowInput:
    """An unconfigured root next to an unconnected object input."""

    def _inner(self) -> Workflow:
        builder = Workflow.builder("merged", result_task="step")
        builder.task(Double, name="twice")
        builder.task(Step, name="step", depends_on={"value": ("twice", "value")})
        return builder.build()

    def test_the_root_takes_its_fields_from_the_merged_input(self) -> None:
        builder = Workflow.builder("outer", result_task="nested")
        builder.task(OpenCounter, name="open_counter")
        builder.task(AddOne, name="add", config_fields=["value"])
        builder.task(
            workflow_task(self._inner(), name="nested"),
            name="nested",
            depends_on={"counter": ("open_counter", "counter"), "value": ("add", "value")},
        )
        config = JobConfiguration({"add": {"value": 1}})

        job = builder.build().run(EmptyConfig(), task_config=config)

        assert job.status == JobStatus.COMPLETED, job.error
        # (1 + 1) * 2 + 10
        assert job.result == NumberOutput(value=14)

    def test_a_job_input_without_the_root_fields_is_rejected(self) -> None:
        with pytest.raises(WorkflowDefinitionError, match="Root task 'twice' expects"):
            Job(self._inner(), EmptyConfig())


# ============================================================
# TestAliasedRootInput
# ============================================================


class AliasedStart(BaseModel):
    start: int = Field(alias="Start")


class AliasedRoot(Task[AliasedStart, InnerMid]):
    name = "aliased_root"

    def run(self, input: AliasedStart, ctx: ExecutionContext) -> InnerMid:
        return InnerMid(value=input.start)


class StepInput(BaseModel):
    value: int
    step: int


class AddStep(Task[StepInput, InnerMid]):
    name = "add_step"

    def run(self, input: StepInput, ctx: ExecutionContext) -> InnerMid:
        return InnerMid(value=input.value + input.step)


class TestAliasedRootInput:
    """The root's input is built from the wrapper's generated input."""

    def _wrapped(self) -> type[Task[Any, Any]]:
        builder = Workflow.builder("inner")
        root = builder.task(AliasedRoot, name="root")
        builder.task(AddStep, name="add", depends_on=root, config_fields=["step"])
        config = JobConfiguration({"add": {"step": 2}})
        return workflow_task(builder.build(), job_configuration=config)

    def test_the_generated_input_of_an_aliased_root_runs(self) -> None:
        Wrapped = self._wrapped()
        input_type = get_input_type(Wrapped)
        assert input_type is not AliasedStart

        for given in (input_type.model_validate({"Start": 1}), AliasedStart(Start=1)):
            assert Wrapped().run(given, ExecutionContext()) == InnerMid(value=3)

    def test_a_job_input_of_the_generated_type_reaches_the_aliased_root(self) -> None:
        # A job whose root is the wrapper gets the wrapper's input as job input.
        Wrapped = self._wrapped()
        outer = Workflow.builder("outer")
        outer.task(Wrapped, name="nested")
        job_input = get_input_type(Wrapped).model_validate({"Start": 1})

        job = outer.build().run(job_input)

        assert job.status == JobStatus.COMPLETED, job.error
        assert job.result == InnerMid(value=3)

    @pytest.mark.parametrize(
        ("field", "data"),
        [
            (Field(alias="Start"), {"Start": 1}),
            (Field(validation_alias=AliasChoices("Start", "begin")), {"Start": 1}),
            (Field(validation_alias=AliasPath("range", "start")), {"range": {"start": 1}}),
            (
                Field(validation_alias=AliasChoices(AliasPath("items", 0), "Start")),
                {"Start": 1},
            ),
            (Field(alias="Start", validation_alias="start"), {"start": 1}),
        ],
    )
    def test_root_input_keys_values_the_way_the_root_reads_them(
        self, field: Any, data: dict[str, Any]
    ) -> None:
        Root = create_model("Root", start=(int, field), other=(int, 0))

        built = root_input(SimpleNamespace(start=1, other=2), Root)

        assert built == Root.model_validate({**data, "other": 2})
        assert built.model_fields_set == {"start", "other"}

    def test_a_path_into_a_list_cannot_be_built_and_is_rejected(self) -> None:
        Root = create_model("Root", start=(int, Field(validation_alias=AliasPath("items", 0))))

        with pytest.raises(ValidationError, match="items"):
            root_input(SimpleNamespace(start=1), Root)
