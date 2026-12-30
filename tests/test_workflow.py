"""Tests for Workflow and WorkflowBuilder."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import BaseModel

from taskmaestro import (
    EmptyConfig,
    ExecutionContext,
    Job,
    JobConfiguration,
    JobStatus,
    Runner,
    Task,
    TaskHandle,
    Workflow,
    WorkflowDefinitionError,
)
from taskmaestro.exceptions import CycleDetectedError, IncompleteInputError
from taskmaestro.hooks.base import BaseHook
from tests.conftest import (
    AddOne,
    AddOneB,
    ConfigOnlyTask,
    Double,
    FanInOutput,
    FanInTask,
    FanInWithConfigTask,
    MergedOutput,
    MergeTask,
    NumberInput,
    NumberOutput,
    Stringify,
)


class TestWorkflowRun:
    def test_run_executes_workflow_with_context_hooks_and_timeout(self) -> None:
        class ContextTask(Task[NumberInput, NumberOutput]):
            name = "context_task"

            def run(self, input: NumberInput, ctx: ExecutionContext) -> NumberOutput:
                return NumberOutput(value=input.value + ctx.resolve("offset"))

        class CompleteHook(BaseHook):
            completed = False

            def on_job_complete(self, job: Job[Any]) -> None:
                self.completed = True

        workflow = Workflow("convenience", tasks=[ContextTask])
        ctx = ExecutionContext()
        ctx.register("offset", 2)
        hook = CompleteHook()

        result = workflow.run(
            NumberInput(value=3),
            hooks=[hook],
            ctx=ctx,
            timeout_seconds=10,
        )

        assert result.status == JobStatus.COMPLETED
        assert result.result == NumberOutput(value=5)
        assert hook.completed

    @pytest.mark.parametrize("as_object", [False, True])
    def test_run_accepts_task_configuration_dictionary_or_object(self, as_object: bool) -> None:
        workflow = (
            Workflow.builder("configured_run")
            .add_task(ConfigOnlyTask, config_fields=["path", "count"])
            .build()
        )
        values = {"config_only_task": {"path": "item", "count": 2}}
        task_config = JobConfiguration(values) if as_object else values

        result = workflow.run(EmptyConfig(), task_config=task_config)

        assert result.status == JobStatus.COMPLETED
        assert result.result is not None
        assert result.result.model_dump() == {"summary": "itemx2"}


class TestLinearWorkflow:
    def test_valid_two_task_chain(self) -> None:
        wf = Workflow(name="test", tasks=[AddOne, Double])
        assert wf.name == "test"
        assert wf.result_task is Double

    def test_valid_three_task_chain(self) -> None:
        wf = Workflow(name="test", tasks=[AddOne, Double, Stringify])
        order = wf.topological_order()
        assert [name for name, _ in order] == ["add_one", "double", "stringify"]

    def test_type_mismatch_raises(self) -> None:
        """Stringify outputs StringOutput, but Double expects NumberOutput."""
        with pytest.raises(WorkflowDefinitionError, match="Type mismatch"):
            Workflow(name="bad", tasks=[AddOne, Stringify, Double])

    def test_single_task_workflow(self) -> None:
        wf = Workflow(name="single", tasks=[AddOne])
        assert wf.result_task is AddOne
        assert wf.topological_order() == [("add_one", AddOne)]

    def test_explicit_result_task_overrides_last(self) -> None:
        wf = Workflow(name="test", tasks=[AddOne, Double], result_task=AddOne)
        assert wf.result_task is AddOne
        assert wf.result_task_name == "add_one"

    def test_empty_workflow(self) -> None:
        wf = Workflow(name="empty")
        assert wf._tasks == {}

    def test_result_task_without_tasks_is_recorded(self) -> None:
        """tasks=None with result_task keeps the name; validation happens on use."""
        wf = Workflow(name="empty", result_task=AddOne)
        assert wf.result_task_name == "add_one"

    def test_empty_task_list_is_rejected(self) -> None:
        """An explicit empty list is a definition error, unlike tasks=None."""
        with pytest.raises(WorkflowDefinitionError, match="empty task list"):
            Workflow(name="empty", tasks=[])

    def test_duplicate_names_raise_not_cycle(self) -> None:
        """Linear shorthand rejects duplicates instead of reporting a bogus cycle."""
        with pytest.raises(WorkflowDefinitionError, match="Duplicate task name 'add_one'"):
            Workflow(name="dup", tasks=[AddOne, AddOne])

    def test_unregistered_result_task_raises(self) -> None:
        with pytest.raises(
            WorkflowDefinitionError, match=r"result_task 'double' is not registered"
        ):
            Workflow(name="test", tasks=[AddOne], result_task=Double)

    def test_subclass_output_is_accepted_on_single_edge(self) -> None:
        """Single-dep edges use type compatibility, not identity."""

        class BaseOut(BaseModel):
            value: int

        class RichOut(BaseOut):
            extra: str = ""

        class Producer(Task[NumberInput, RichOut]):
            name = "producer"

            def run(self, input: NumberInput, ctx: ExecutionContext) -> RichOut:
                return RichOut(value=input.value)

        class Consumer(Task[BaseOut, NumberOutput]):
            name = "consumer"

            def run(self, input: BaseOut, ctx: ExecutionContext) -> NumberOutput:
                return NumberOutput(value=input.value)

        wf = Workflow(name="sub", tasks=[Producer, Consumer])
        assert wf.result_task is Consumer

    def test_incompatible_single_edge_message_is_complete(self) -> None:
        class Consumer(Task[NumberInput, NumberOutput]):
            name = "consumer"

            def run(self, input: NumberInput, ctx: ExecutionContext) -> NumberOutput:
                return NumberOutput(value=1)

        with pytest.raises(
            WorkflowDefinitionError,
            match=r"add_one outputs NumberOutput but consumer expects NumberInput",
        ):
            Workflow(name="bad", tasks=[AddOne, Consumer])


class TestTaskHandles:
    def test_task_adds_task_and_returns_typed_handle(self) -> None:
        builder = Workflow.builder("handles")
        add_one = builder.task(AddOne)
        builder.add_task(Double, depends_on=add_one)
        workflow = builder.build()

        assert isinstance(add_one, TaskHandle)
        assert add_one.name == "add_one"
        assert add_one.output_type is NumberOutput
        result = Runner().run(Job(workflow, NumberInput(value=3)))
        assert result.status == JobStatus.COMPLETED
        assert result.result == NumberOutput(value=8)

    def test_handles_disambiguate_repeated_task_class(self) -> None:
        builder = Workflow.builder("named_handles")
        first = builder.task(AddOne, name="first")
        second = builder.task(AddOne, name="second")
        builder.task(FanInTask, a=first, b=second)

        result = Runner().run(Job(builder.build(), NumberInput(value=2)))

        assert result.result == FanInOutput(total=6)

    def test_keyword_dependencies_cannot_be_mixed_with_depends_on(self) -> None:
        builder = Workflow.builder("mixed_dependencies")
        first = builder.task(AddOne)
        second = builder.task(AddOneB)

        with pytest.raises(WorkflowDefinitionError, match="either depends_on or keyword"):
            builder.task(FanInTask, depends_on={"a": first}, b=second)

    def test_output_field_handle_routes_field(self) -> None:
        class Envelope(BaseModel):
            number: NumberOutput

        class ProduceEnvelope(Task[NumberInput, Envelope]):
            name = "produce_handle_envelope"

            def run(self, input: NumberInput, ctx: ExecutionContext) -> Envelope:
                return Envelope(number=NumberOutput(value=input.value + 1))

        builder = Workflow.builder("field_handle")
        envelope = builder.task(ProduceEnvelope)
        builder.task(Double, depends_on=envelope.field("number"))

        result = Runner().run(Job(builder.build(), NumberInput(value=3)))
        assert result.result == NumberOutput(value=8)

    def test_output_field_handle_can_be_used_in_fan_in(self) -> None:
        class Envelope(BaseModel):
            number: NumberOutput

        class ProduceEnvelope(Task[NumberInput, Envelope]):
            name = "produce_fan_in_envelope"

            def run(self, input: NumberInput, ctx: ExecutionContext) -> Envelope:
                return Envelope(number=NumberOutput(value=input.value + 1))

        builder = Workflow.builder("field_handle_fan_in")
        envelope = builder.task(ProduceEnvelope)
        other = builder.task(AddOneB)
        builder.task(
            FanInTask,
            depends_on={"a": envelope.field("number"), "b": other},
        )

        result = builder.build().run(NumberInput(value=3))
        assert result.result == FanInOutput(total=8)

    def test_output_field_handle_rejects_unknown_field_immediately(self) -> None:
        builder = Workflow.builder("bad_field_handle")
        handle = builder.task(AddOne)

        with pytest.raises(WorkflowDefinitionError, match="Field 'missing' not found"):
            handle.field("missing")

    def test_handle_from_another_builder_is_rejected(self) -> None:
        first_builder = Workflow.builder("first")
        foreign = first_builder.task(AddOne)
        second_builder = Workflow.builder("second")

        with pytest.raises(WorkflowDefinitionError, match="different workflow builder"):
            second_builder.task(Double, depends_on=foreign)

    def test_stale_handle_is_rejected(self) -> None:
        builder = Workflow.builder("stale")
        stale = builder.task(AddOne)
        del builder._workflow._tasks[stale.name]

        with pytest.raises(WorkflowDefinitionError, match="is not registered"):
            builder.task(Double, depends_on=stale)

    def test_handle_can_select_result_task(self) -> None:
        builder = Workflow.builder("explicit_result")
        selected = builder.task(AddOne)
        builder.task(AddOneB)
        workflow = builder.set_result_task(selected).build()

        assert workflow.result_task_name == "add_one"


class TestBuilderSnapshot:
    """build() returns an independent workflow, not the builder's live state."""

    def test_builder_changes_after_build_do_not_leak(self) -> None:
        builder = Workflow.builder("snapshot")
        builder.add_task(AddOne)
        workflow = builder.build()

        builder.add_task(Double, depends_on=AddOne)

        assert [name for name, _ in workflow.topological_order()] == ["add_one"]
        assert workflow.result_task_name == "add_one"
        result = workflow.run(NumberInput(value=1))
        assert result.status == JobStatus.COMPLETED
        assert result.result == NumberOutput(value=2)

    def test_builder_can_be_extended_and_rebuilt(self) -> None:
        builder = Workflow.builder("rebuild")
        builder.add_task(AddOne)
        first = builder.build()
        builder.add_task(Double, depends_on=AddOne)
        second = builder.build()

        assert first is not second
        assert first.result_task_name == "add_one"
        assert second.result_task_name == "double"
        assert second.run(NumberInput(value=1)).result == NumberOutput(value=4)

    def test_validation_rewrites_do_not_touch_builder_state(self) -> None:
        """Mapped fan-in unwrapping rewrites the built workflow's own dependency copy."""
        from taskmaestro import MappedOutput, TaskMap

        class ItemInput(BaseModel):
            key: str
            value: int

        class Item(Task[ItemInput, NumberOutput]):
            name = "item"

            def run(self, input: ItemInput, ctx: ExecutionContext) -> NumberOutput:
                return NumberOutput(value=input.value)  # pragma: no cover - never run

        class SumInput(BaseModel):
            values: dict[str, NumberOutput]

        class Sum(Task[SumInput, NumberOutput]):
            name = "sum"

            def run(self, input: SumInput, ctx: ExecutionContext) -> NumberOutput:
                return NumberOutput(value=0)  # pragma: no cover - never run

        builder = Workflow.builder("mapped")
        builder.add_task(Item, mapped_over=TaskMap("items", "key", "value"))
        builder.add_task(Sum, depends_on={"values": Item})
        workflow = builder.build()

        assert workflow.get_dependencies("sum") == {"values": ("item", "root")}
        assert builder._workflow.get_dependencies("sum") == {"values": "item"}
        assert workflow.get_output_annotation("item") == MappedOutput[NumberOutput]


class TestDAGWorkflow:
    def test_fan_in_workflow(self) -> None:
        wf = (
            Workflow.builder(name="fan_in")
            .add_task(AddOne)
            .add_task(AddOneB)
            .add_task(FanInTask, depends_on={"a": AddOne, "b": AddOneB})
            .build()
        )
        assert wf.result_task is FanInTask

    def test_fan_out_workflow(self) -> None:
        """Two tasks depend on the same upstream."""
        wf = (
            Workflow.builder(name="fan_out", result_task=Stringify)
            .add_task(AddOne)
            .add_task(Double, depends_on=AddOne)
            .add_task(Stringify, depends_on=AddOne)
            .build()
        )
        order = wf.topological_order()
        assert order[0] == ("add_one", AddOne)
        assert set(order[1:]) == {("double", Double), ("stringify", Stringify)}

    def test_duplicate_task_name_raises(self) -> None:
        with pytest.raises(WorkflowDefinitionError, match="Duplicate"):
            Workflow.builder(name="bad").add_task(AddOne).add_task(AddOne).build()

    def test_cycle_detection(self) -> None:
        """Mutual dependency creates a cycle."""

        class TaskA(Task[NumberInput, NumberOutput]):
            name = "task_a"

            def run(self, input: NumberInput, ctx: ExecutionContext) -> NumberOutput:
                return NumberOutput(value=input.value)

        class TaskB(Task[NumberOutput, NumberInput]):
            name = "task_b"

            def run(self, input: NumberOutput, ctx: ExecutionContext) -> NumberInput:
                return NumberInput(value=input.value)

        # Use string forward references to create a cycle
        with pytest.raises(CycleDetectedError):
            (
                Workflow.builder(name="bad")
                .add_task(TaskA, depends_on="task_b")
                .add_task(TaskB, depends_on=TaskA)
                .build()
            )

    def test_incomplete_fan_in_raises(self) -> None:
        """Fan-in task with missing required field."""

        class PartialInput(BaseModel):
            a: NumberOutput
            b: NumberOutput
            c: NumberOutput

        class PartialTask(Task[PartialInput, FanInOutput]):
            name = "partial_task"

            def run(self, input: PartialInput, ctx: ExecutionContext) -> FanInOutput:
                return FanInOutput(total=0)

        with pytest.raises(IncompleteInputError, match="Required field 'c'"):
            (
                Workflow.builder(name="bad")
                .add_task(AddOne)
                .add_task(AddOneB)
                .add_task(
                    PartialTask,
                    depends_on={"a": AddOne, "b": AddOneB},
                )
                .build()
            )

    def test_fan_in_type_mismatch(self) -> None:
        """Fan-in field type doesn't match upstream output."""

        class MismatchInput(BaseModel):
            a: NumberOutput
            b: str  # type: ignore[assignment]

        class MismatchTask(Task[MismatchInput, FanInOutput]):
            name = "mismatch_task"

            def run(self, input: MismatchInput, ctx: ExecutionContext) -> FanInOutput:
                return FanInOutput(total=0)

        with pytest.raises(WorkflowDefinitionError, match="Fan-in type mismatch"):
            (
                Workflow.builder(name="bad")
                .add_task(AddOne)
                .add_task(AddOneB)
                .add_task(
                    MismatchTask,
                    depends_on={"a": AddOne, "b": AddOneB},
                )
                .build()
            )

    def test_fan_in_unknown_field_raises(self) -> None:
        with pytest.raises(WorkflowDefinitionError, match="not found"):
            (
                Workflow.builder(name="bad")
                .add_task(AddOne)
                .add_task(
                    FanInTask,
                    depends_on={"a": AddOne, "nonexistent": AddOne},
                )
                .build()
            )


class TestTopologicalOrder:
    def test_linear_order(self) -> None:
        wf = Workflow(name="test", tasks=[AddOne, Double])
        order = wf.topological_order()
        assert order == [("add_one", AddOne), ("double", Double)]

    def test_dag_order_respects_dependencies(self) -> None:
        wf = (
            Workflow.builder(name="dag")
            .add_task(AddOne)
            .add_task(AddOneB)
            .add_task(FanInTask, depends_on={"a": AddOne, "b": AddOneB})
            .build()
        )
        order = wf.topological_order()
        # FanInTask must come after both AddOne and AddOneB
        assert order[-1] == ("fan_in_task", FanInTask)
        assert set(order[:2]) == {("add_one", AddOne), ("add_one_b", AddOneB)}


class TestResultTask:
    def test_auto_detect_sole_sink(self) -> None:
        wf = Workflow(name="test", tasks=[AddOne, Double])
        assert wf.result_task is Double

    def test_explicit_result_task(self) -> None:
        wf = (
            Workflow.builder(name="test", result_task=Double)
            .add_task(AddOne)
            .add_task(Double, depends_on=AddOne)
            .add_task(Stringify, depends_on=AddOne)
            .build()
        )
        assert wf.result_task is Double

    def test_ambiguous_sinks_raises(self) -> None:
        with pytest.raises(WorkflowDefinitionError, match="sink tasks"):
            (
                Workflow.builder(name="bad")
                .add_task(AddOne)
                .add_task(Double, depends_on=AddOne)
                .add_task(Stringify, depends_on=AddOne)
                .build()
            )


class TestOutputFieldRouting:
    """Tests for Feature 2: output field routing via tuple deps."""

    def test_generic_field_mismatch_message_keeps_type_args(self) -> None:
        """The message says list[int], not just 'list'."""

        class ListOut(BaseModel):
            items: list[int]

        class Producer(Task[NumberInput, ListOut]):
            name = "producer"

            def run(self, input: NumberInput, ctx: ExecutionContext) -> ListOut:
                return ListOut(items=[])

        with pytest.raises(
            WorkflowDefinitionError,
            match=r"producer\.items is list\[int\] but double expects NumberOutput",
        ):
            (
                Workflow.builder("bad")
                .add_task(Producer)
                .add_task(Double, depends_on=(Producer, "items"))
                .build()
            )

    def test_field_ref_with_config_fields_raises(self) -> None:
        """A field-routed input has no fields to merge config into, so reject it."""

        class Wrapped(BaseModel):
            inner: NumberInput
            note: str

        class Producer(Task[NumberInput, Wrapped]):
            name = "producer"

            def run(self, input: NumberInput, ctx: ExecutionContext) -> Wrapped:
                return Wrapped(inner=input, note="")  # pragma: no cover - never run

        with pytest.raises(
            WorkflowDefinitionError,
            match=r"output field 'producer\.inner' and cannot also declare config_fields",
        ):
            (
                Workflow.builder("bad")
                .add_task(Producer)
                .add_task(AddOne, depends_on=(Producer, "inner"), config_fields=["value"])
                .build()
            )

    def test_named_field_ref_with_config_fields_merges(self) -> None:
        """The suggested named-dependency form combines a routed field with config."""

        class Wrapped(BaseModel):
            number: NumberOutput

        class Producer(Task[NumberInput, Wrapped]):
            name = "producer"

            def run(self, input: NumberInput, ctx: ExecutionContext) -> Wrapped:
                return Wrapped(number=NumberOutput(value=input.value))

        wf = (
            Workflow.builder("ok")
            .add_task(Producer)
            .add_task(
                FanInWithConfigTask,
                depends_on={"a": (Producer, "number")},
                config_fields=["extra"],
            )
            .build()
        )
        result = wf.run(NumberInput(value=4), task_config={"fan_in_with_config": {"extra": "x"}})
        assert result.status == JobStatus.COMPLETED
        assert result.result.combined == "x:4"  # type: ignore[union-attr]

    def test_field_ref_accepts_subclass(self) -> None:
        """Field-ref edges use type compatibility, not identity."""

        class RichNumber(NumberOutput):
            note: str = ""

        class Wrapped(BaseModel):
            inner: RichNumber

        class Producer(Task[NumberInput, Wrapped]):
            name = "producer"

            def run(self, input: NumberInput, ctx: ExecutionContext) -> Wrapped:
                return Wrapped(inner=RichNumber(value=input.value))

        wf = (
            Workflow.builder("ok")
            .add_task(Producer)
            .add_task(Double, depends_on=(Producer, "inner"))
            .build()
        )
        assert wf.result_task is Double

    def test_valid_field_ref(self) -> None:
        """Single field ref validates and builds."""

        class MultiOut(BaseModel):
            stats: NumberOutput
            keywords: NumberOutput

        class Producer(Task[NumberInput, MultiOut]):
            name = "producer"

            def run(self, input: NumberInput, ctx: ExecutionContext) -> MultiOut:
                return MultiOut(
                    stats=NumberOutput(value=input.value),
                    keywords=NumberOutput(value=input.value * 2),
                )

        wf = (
            Workflow.builder("field_ref", result_task=Double)
            .add_task(Producer)
            .add_task(Double, depends_on=(Producer, "stats"))
            .build()
        )
        assert wf.result_task is Double

    def test_field_ref_nonexistent_field_raises(self) -> None:
        class MultiOut(BaseModel):
            stats: NumberOutput

        class Producer(Task[NumberInput, MultiOut]):
            name = "producer"

            def run(self, input: NumberInput, ctx: ExecutionContext) -> MultiOut:
                return MultiOut(stats=NumberOutput(value=0))

        with pytest.raises(WorkflowDefinitionError, match="Field 'bad_field' not found"):
            (
                Workflow.builder("bad")
                .add_task(Producer)
                .add_task(Double, depends_on=(Producer, "bad_field"))
                .build()
            )

    def test_field_ref_type_mismatch_raises(self) -> None:
        class MultiOut(BaseModel):
            stats: NumberOutput
            text: str

        class Producer(Task[NumberInput, MultiOut]):
            name = "producer"

            def run(self, input: NumberInput, ctx: ExecutionContext) -> MultiOut:
                return MultiOut(stats=NumberOutput(value=0), text="hello")

        # Double expects NumberOutput as input, but "text" field is str
        with pytest.raises(WorkflowDefinitionError, match="Type mismatch"):
            (
                Workflow.builder("bad")
                .add_task(Producer)
                .add_task(Double, depends_on=(Producer, "text"))
                .build()
            )

    def test_fan_in_with_field_refs(self) -> None:
        """Mixed fan-in: some values are field refs, some are whole outputs."""

        class MultiOut(BaseModel):
            a: NumberOutput
            b: NumberOutput

        class Producer(Task[NumberInput, MultiOut]):
            name = "producer"

            def run(self, input: NumberInput, ctx: ExecutionContext) -> MultiOut:
                return MultiOut(
                    a=NumberOutput(value=1),
                    b=NumberOutput(value=2),
                )

        wf = (
            Workflow.builder("mixed")
            .add_task(Producer)
            .add_task(AddOneB)
            .add_task(
                FanInTask,
                depends_on={
                    "a": (Producer, "a"),
                    "b": AddOneB,
                },
            )
            .build()
        )
        assert wf.result_task is FanInTask

    def test_fan_in_field_ref_nonexistent_raises(self) -> None:
        class MultiOut(BaseModel):
            a: NumberOutput

        class Producer(Task[NumberInput, MultiOut]):
            name = "producer"

            def run(self, input: NumberInput, ctx: ExecutionContext) -> MultiOut:
                return MultiOut(a=NumberOutput(value=0))

        with pytest.raises(WorkflowDefinitionError, match="Field 'nope' not found"):
            (
                Workflow.builder("bad")
                .add_task(Producer)
                .add_task(AddOneB)
                .add_task(
                    FanInTask,
                    depends_on={
                        "a": (Producer, "nope"),
                        "b": AddOneB,
                    },
                )
                .build()
            )

    def test_topological_order_with_tuple_deps(self) -> None:
        class MultiOut(BaseModel):
            stats: NumberOutput
            keywords: NumberOutput

        class Producer(Task[NumberInput, MultiOut]):
            name = "producer"

            def run(self, input: NumberInput, ctx: ExecutionContext) -> MultiOut:
                return MultiOut(
                    stats=NumberOutput(value=0),
                    keywords=NumberOutput(value=0),
                )

        wf = (
            Workflow.builder("topo", result_task=Stringify)
            .add_task(Producer)
            .add_task(Double, depends_on=(Producer, "stats"))
            .add_task(Stringify, depends_on=Double)
            .build()
        )
        order = wf.topological_order()
        names = [name for name, _ in order]
        assert names.index("producer") < names.index("double")
        assert names.index("double") < names.index("stringify")

    def test_sink_detection_with_tuple_deps(self) -> None:
        """Tuple deps correctly mark upstream as having dependents."""

        class MultiOut(BaseModel):
            stats: NumberOutput
            other: NumberOutput

        class Producer(Task[NumberInput, MultiOut]):
            name = "producer"

            def run(self, input: NumberInput, ctx: ExecutionContext) -> MultiOut:
                return MultiOut(stats=NumberOutput(value=0), other=NumberOutput(value=0))

        wf = (
            Workflow.builder("sink_test")
            .add_task(Producer)
            .add_task(Double, depends_on=(Producer, "stats"))
            .build()
        )
        # Double is the only sink; Producer is not (it has a dependent)
        assert wf.result_task is Double

    def test_get_dependencies_tuple(self) -> None:
        class MultiOut(BaseModel):
            stats: NumberOutput

        class Producer(Task[NumberInput, MultiOut]):
            name = "producer"

            def run(self, input: NumberInput, ctx: ExecutionContext) -> MultiOut:
                return MultiOut(stats=NumberOutput(value=0))

        wf = (
            Workflow.builder("deps_test")
            .add_task(Producer)
            .add_task(Double, depends_on=(Producer, "stats"))
            .build()
        )
        deps = wf.get_dependencies("double")
        assert deps == ("producer", "stats")


class TestResultTaskNotSet:
    def test_result_task_not_set_raises(self) -> None:
        """Accessing result_task on a workflow with no result task raises."""
        wf = Workflow(name="empty")
        with pytest.raises(WorkflowDefinitionError, match="No result task set"):
            _ = wf.result_task


class TestGetDependencies:
    def test_root_task_deps_none(self) -> None:
        wf = Workflow(name="test", tasks=[AddOne, Double])
        assert wf.get_dependencies("add_one") is None

    def test_single_dep_string(self) -> None:
        wf = Workflow(name="test", tasks=[AddOne, Double])
        assert wf.get_dependencies("double") == "add_one"

    def test_fan_in_deps_dict(self) -> None:
        wf = (
            Workflow.builder(name="fan_in")
            .add_task(AddOne)
            .add_task(AddOneB)
            .add_task(FanInTask, depends_on={"a": AddOne, "b": AddOneB})
            .build()
        )
        deps = wf.get_dependencies("fan_in_task")
        assert deps == {"a": "add_one", "b": "add_one_b"}


class TestInputRootNames:
    def test_excludes_configured_mapped_and_dependent_tasks(self) -> None:
        from taskmaestro import TaskMap

        class ItemInput(BaseModel):
            key: str
            value: int

        class Mapped(Task[ItemInput, NumberOutput]):
            name = "mapped"

            def run(self, input: ItemInput, ctx: ExecutionContext) -> NumberOutput:
                return NumberOutput(value=input.value)  # pragma: no cover - never run

        wf = (
            Workflow.builder("roots", result_task="double")
            .add_task(AddOneB)
            .add_task(ConfigOnlyTask, config_fields=["path", "count"])
            .add_task(Mapped, mapped_over=TaskMap("items", "key", "value"))
            .add_task(AddOne)
            .add_task(Double, depends_on=AddOne)
            .build()
        )
        assert wf.input_root_names() == ["add_one_b", "add_one"]


class TestNamedTaskInstances:
    """Tests for using the same Task class with different names."""

    def test_same_class_different_names(self) -> None:
        """Same class added twice with different name= parameters builds successfully."""
        wf = (
            Workflow.builder(name="named")
            .add_task(AddOne, name="first")
            .add_task(AddOne, name="second")
            .add_task(
                FanInTask,
                depends_on={"a": "first", "b": "second"},
            )
            .build()
        )
        assert wf.result_task is FanInTask
        order = wf.topological_order()
        names = [name for name, _ in order]
        assert "first" in names
        assert "second" in names

    def test_string_dep_resolves(self) -> None:
        """depends_on with string name reference resolves correctly."""
        wf = (
            Workflow.builder(name="str_dep")
            .add_task(AddOne, name="step_one")
            .add_task(Double, depends_on="step_one")
            .build()
        )
        assert wf.get_dependencies("double") == "step_one"

    def test_class_ref_still_works_unambiguous(self) -> None:
        """Class reference in depends_on works when unambiguous (backwards compat)."""
        wf = (
            Workflow.builder(name="compat")
            .add_task(AddOne)
            .add_task(Double, depends_on=AddOne)
            .build()
        )
        assert wf.get_dependencies("double") == "add_one"

    def test_ambiguous_class_ref_raises(self) -> None:
        """Ambiguous class reference raises WorkflowDefinitionError."""
        with pytest.raises(WorkflowDefinitionError, match="Ambiguous reference"):
            (
                Workflow.builder(name="bad")
                .add_task(AddOne, name="first")
                .add_task(AddOne, name="second")
                .add_task(Double, depends_on=AddOne)
                .build()
            )

    def test_fan_in_mixed_string_and_class(self) -> None:
        """Fan-in dict with mixed string/class references."""
        wf = (
            Workflow.builder(name="mixed")
            .add_task(AddOne, name="branch_a")
            .add_task(AddOneB)
            .add_task(
                FanInTask,
                depends_on={"a": "branch_a", "b": AddOneB},
            )
            .build()
        )
        deps = wf.get_dependencies("fan_in_task")
        assert deps == {"a": "branch_a", "b": "add_one_b"}

    def test_type_validation_named_instances(self) -> None:
        """Type validation works for named instances (same I/O types)."""
        wf = (
            Workflow.builder(name="typed")
            .add_task(AddOne, name="first")
            .add_task(Double, depends_on="first")
            .build()
        )
        assert wf.result_task is Double

    def test_result_task_name_property(self) -> None:
        """result_task_name property returns the registered name."""
        wf = (
            Workflow.builder(name="rtn", result_task="custom_name")
            .add_task(AddOne, name="custom_name")
            .build()
        )
        assert wf.result_task_name == "custom_name"

    def test_result_task_name_not_set_raises(self) -> None:
        """result_task_name raises when no result task set."""
        wf = Workflow(name="empty")
        with pytest.raises(WorkflowDefinitionError, match="No result task set"):
            _ = wf.result_task_name

    def test_result_task_as_string(self) -> None:
        """result_task can be passed as string to builder."""
        wf = (
            Workflow.builder(name="str_result", result_task="my_double")
            .add_task(AddOne)
            .add_task(Double, name="my_double", depends_on=AddOne)
            .add_task(Stringify, depends_on=AddOne)
            .build()
        )
        assert wf.result_task is Double
        assert wf.result_task_name == "my_double"

    def test_unknown_result_task_string_raises_at_build(self) -> None:
        """A result_task name that was never added fails in build(), not later."""
        with pytest.raises(
            WorkflowDefinitionError,
            match=r"result_task 'nope' is not registered.*known tasks: \['add_one', 'double'\]",
        ):
            (
                Workflow.builder(name="bad", result_task="nope")
                .add_task(AddOne)
                .add_task(Double, depends_on=AddOne)
                .build()
            )

    def test_dep_not_found_string_raises(self) -> None:
        """String dependency that doesn't exist raises."""
        with pytest.raises(WorkflowDefinitionError, match="not registered"):
            (
                Workflow.builder(name="bad")
                .add_task(AddOne)
                .add_task(Double, depends_on="nonexistent")
                .build()
            )

    def test_dep_not_found_class_raises(self) -> None:
        """Class dependency that hasn't been added raises."""
        with pytest.raises(WorkflowDefinitionError, match="not found"):
            (Workflow.builder(name="bad").add_task(Double, depends_on=AddOne).build())

    def test_tuple_dep_with_string_name(self) -> None:
        """Tuple dependency with string name reference."""

        class MultiOut(BaseModel):
            stats: NumberOutput

        class Producer(Task[NumberInput, MultiOut]):
            name = "producer"

            def run(self, input: NumberInput, ctx: ExecutionContext) -> MultiOut:
                return MultiOut(stats=NumberOutput(value=0))

        wf = (
            Workflow.builder("tuple_str")
            .add_task(Producer, name="my_producer")
            .add_task(Double, depends_on=("my_producer", "stats"))
            .build()
        )
        assert wf.get_dependencies("double") == ("my_producer", "stats")

    def test_fan_in_tuple_with_string_name(self) -> None:
        """Fan-in with tuple field ref using string name."""

        class MultiOut(BaseModel):
            a: NumberOutput
            b: NumberOutput

        class Producer(Task[NumberInput, MultiOut]):
            name = "producer"

            def run(self, input: NumberInput, ctx: ExecutionContext) -> MultiOut:
                return MultiOut(
                    a=NumberOutput(value=1),
                    b=NumberOutput(value=2),
                )

        wf = (
            Workflow.builder("fan_in_str")
            .add_task(Producer, name="my_producer")
            .add_task(AddOneB)
            .add_task(
                FanInTask,
                depends_on={
                    "a": ("my_producer", "a"),
                    "b": AddOneB,
                },
            )
            .build()
        )
        assert wf.result_task is FanInTask


class TestConfigFields:
    """Tests for config_fields support in workflow validation."""

    def test_root_task_with_config_fields(self) -> None:
        """Root task with config_fields covering all required fields validates."""
        wf = (
            Workflow.builder("root_cfg")
            .add_task(ConfigOnlyTask, config_fields=["path", "count"])
            .build()
        )
        assert wf.get_config_fields("config_only_task") == {"path", "count"}

    def test_root_task_config_fields_incomplete_raises(self) -> None:
        """Root task with config_fields not covering all required fields raises."""
        with pytest.raises(IncompleteInputError, match="Required field 'count'"):
            (Workflow.builder("bad").add_task(ConfigOnlyTask, config_fields=["path"]).build())

    def test_root_task_config_field_not_on_model_raises(self) -> None:
        """Config field that doesn't exist on input model raises."""
        with pytest.raises(WorkflowDefinitionError, match="Config field 'nonexistent'"):
            (
                Workflow.builder("bad")
                .add_task(
                    ConfigOnlyTask,
                    config_fields=["path", "count", "nonexistent"],
                )
                .build()
            )

    def test_root_task_misspelled_config_field_is_reported_before_missing_ones(self) -> None:
        with pytest.raises(WorkflowDefinitionError, match="Config field 'cuont'"):
            Workflow.builder("bad").add_task(
                ConfigOnlyTask, config_fields=["path", "cuont"]
            ).build()

    def test_single_dep_with_config_fields(self) -> None:
        """Single dep + config_fields: upstream fields + config cover all required."""
        wf = (
            Workflow.builder("merge")
            .add_task(AddOne)
            .add_task(
                MergeTask,
                depends_on=AddOne,
                config_fields=["label"],
            )
            .build()
        )
        assert wf.get_config_fields("merge_task") == {"label"}

    def test_single_dep_with_config_fields_incomplete_raises(self) -> None:
        """Single dep + config_fields not covering required field raises."""

        class NeedsMoreInput(BaseModel):
            value: int
            label: str
            extra: str

        class NeedsMoreTask(Task[NeedsMoreInput, MergedOutput]):
            name = "needs_more"

            def run(self, input: NeedsMoreInput, ctx: ExecutionContext) -> MergedOutput:
                return MergedOutput(result="")

        with pytest.raises(IncompleteInputError, match="Required field 'extra'"):
            (
                Workflow.builder("bad")
                .add_task(AddOne)
                .add_task(
                    NeedsMoreTask,
                    depends_on=AddOne,
                    config_fields=["label"],
                )
                .build()
            )

    def test_single_dep_config_field_not_on_model_raises(self) -> None:
        """Config field not on downstream input model raises."""
        with pytest.raises(WorkflowDefinitionError, match="Config field 'nonexistent'"):
            (
                Workflow.builder("bad")
                .add_task(AddOne)
                .add_task(
                    MergeTask,
                    depends_on=AddOne,
                    config_fields=["label", "nonexistent"],
                )
                .build()
            )

    def test_single_dep_with_config_type_mismatch_raises(self) -> None:
        """Upstream output field type incompatible with downstream input field raises."""

        class BadDownInput(BaseModel):
            value: str  # upstream provides int, this expects str
            label: str

        class BadDownTask(Task[BadDownInput, MergedOutput]):
            name = "bad_down"

            def run(self, input: BadDownInput, ctx: ExecutionContext) -> MergedOutput:
                return MergedOutput(result="")

        with pytest.raises(WorkflowDefinitionError, match="Type mismatch"):
            (
                Workflow.builder("bad")
                .add_task(AddOne)
                .add_task(
                    BadDownTask,
                    depends_on=AddOne,
                    config_fields=["label"],
                )
                .build()
            )

    def test_fan_in_with_config_fields(self) -> None:
        """Fan-in + config_fields: mapped fields + config cover all required."""
        wf = (
            Workflow.builder("fan_cfg")
            .add_task(AddOne)
            .add_task(
                FanInWithConfigTask,
                depends_on={"a": AddOne},
                config_fields=["extra"],
            )
            .build()
        )
        assert wf.get_config_fields("fan_in_with_config") == {"extra"}

    def test_fan_in_with_config_fields_incomplete_raises(self) -> None:
        """Fan-in + config_fields not covering a required field raises."""
        with pytest.raises(IncompleteInputError, match="Required field 'extra'"):
            (
                Workflow.builder("bad")
                .add_task(AddOne)
                .add_task(
                    FanInWithConfigTask,
                    depends_on={"a": AddOne},
                    # missing config_fields=["extra"]
                )
                .build()
            )

    def test_fan_in_config_field_not_on_model_raises(self) -> None:
        """Config field not on fan-in input model raises."""
        with pytest.raises(WorkflowDefinitionError, match="Config field 'bogus'"):
            (
                Workflow.builder("bad")
                .add_task(AddOne)
                .add_task(
                    FanInWithConfigTask,
                    depends_on={"a": AddOne},
                    config_fields=["extra", "bogus"],
                )
                .build()
            )

    def test_backward_compat_no_config_fields(self) -> None:
        """Workflows without config_fields work as before."""
        wf = Workflow(name="compat", tasks=[AddOne, Double])
        assert wf.get_config_fields("add_one") == set()
        assert wf.get_config_fields("double") == set()

    def test_get_config_fields_default(self) -> None:
        """get_config_fields returns empty set for unknown task."""
        wf = Workflow(name="empty")
        assert wf.get_config_fields("nonexistent") == set()


class LabeledAddOne(Task[NumberInput, NumberOutput]):
    name = "labeled_add_one"
    display_name = "Add One"

    def run(self, input: NumberInput, ctx: ExecutionContext) -> NumberOutput:
        return NumberOutput(value=input.value + 1)


class LabeledAddOneChild(LabeledAddOne):
    pass


class TestDescriptions:
    @pytest.mark.parametrize("value", ["", "  ", 3])
    def test_blank_description_is_rejected(self, value: Any) -> None:
        with pytest.raises(WorkflowDefinitionError, match="description"):
            Workflow("wf", [LabeledAddOne], description=value)
        with pytest.raises(WorkflowDefinitionError, match="description"):
            Workflow.builder("wf", description=value)

    def test_description_is_kept_by_build_and_as_task(self) -> None:
        wf = Workflow.builder("wf", description="Adds one.").add_task(LabeledAddOne).build()
        assert wf.description == "Adds one."
        assert wf.as_task().__doc__ == "Adds one."
        assert Workflow("plain", [LabeledAddOne]).description is None


class TestDisplayNames:
    def test_instance_overrides_class_which_overrides_name(self) -> None:
        builder = Workflow.builder("wf", display_name="My Workflow", result_task="double")
        builder.add_task(LabeledAddOne, config_fields=["value"])
        builder.add_task(LabeledAddOne, name="second", display_name="Second step")
        builder.add_task(Double, depends_on="second")
        wf = builder.build()

        assert wf.title == "My Workflow"
        assert wf.task_display_name("labeled_add_one") == "Add One"
        assert wf.task_display_name("second") == "Second step"
        assert wf.task_display_name("double") == "double"
        assert wf.instance_display_name("labeled_add_one") is None
        assert wf.instance_display_name("second") == "Second step"

    def test_title_falls_back_to_name(self) -> None:
        wf = Workflow("plain", [AddOne], display_name=None)
        assert wf.title == "plain"
        assert Workflow("linear", [AddOne], display_name="Linear").title == "Linear"

    def test_class_display_name_is_not_inherited(self) -> None:
        assert LabeledAddOneChild.display_name is None

    @pytest.mark.parametrize("value", ["", "   "])
    def test_blank_display_names_are_rejected(self, value: str) -> None:
        with pytest.raises(WorkflowDefinitionError, match="display_name"):
            Workflow.builder("wf", display_name=value)
        with pytest.raises(WorkflowDefinitionError, match="display_name"):
            Workflow.builder("wf").add_task(AddOne, display_name=value)
        with pytest.raises(WorkflowDefinitionError, match="display_name"):

            class Blank(AddOne):
                display_name = value

    def test_built_workflow_is_unaffected_by_later_builder_changes(self) -> None:
        builder = Workflow.builder("wf", result_task="add_one")
        builder.add_task(AddOne, display_name="First")
        first = builder.build()
        builder.add_task(Double, display_name="Later", depends_on="add_one")
        assert first.task_display_name("add_one") == "First"
        assert "double" not in first._display_names

    def test_nested_workflow_task_inherits_or_overrides_display_name(self) -> None:
        inner = Workflow("inner", [AddOne], display_name="Inner Flow")
        assert inner.as_task().display_name == "Inner Flow"
        assert inner.as_task(display_name="Override").display_name == "Override"
        outer = Workflow.builder("outer").add_task(inner.as_task()).build()
        assert outer.task_display_name("inner") == "Inner Flow"
