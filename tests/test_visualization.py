"""Tests for Mermaid diagram visualization."""

from __future__ import annotations

import pytest
from pydantic import BaseModel

from taskmaestro import ExecutionContext, ObjectModel, Task, Workflow, to_mermaid

# --- Models for fan-in DAG test ---


class TextInput(BaseModel):
    text: str


class WordStatsOutput(BaseModel):
    word_count: int


class KeywordsOutput(BaseModel):
    keywords: list[str]


class ReportInput(BaseModel):
    stats: WordStatsOutput
    keywords: KeywordsOutput


class Report(BaseModel):
    summary: str


# --- Tasks ---


class WordStats(Task[TextInput, WordStatsOutput]):
    name = "word_stats"

    def run(self, input: TextInput, ctx: ExecutionContext) -> WordStatsOutput:
        return WordStatsOutput(word_count=len(input.text.split()))


class Keywords(Task[TextInput, KeywordsOutput]):
    name = "keywords"

    def run(self, input: TextInput, ctx: ExecutionContext) -> KeywordsOutput:
        return KeywordsOutput(keywords=input.text.split()[:3])


class BuildReport(Task[ReportInput, Report]):
    name = "build_report"

    def run(self, input: ReportInput, ctx: ExecutionContext) -> Report:
        return Report(summary="done")


# --- Tests ---


class TestLinearWorkflow:
    def test_linear_three_tasks(self) -> None:
        from tests.conftest import AddOne, Double, Stringify

        wf = Workflow("linear", [AddOne, Double, Stringify])
        result = to_mermaid(wf)

        # Check title and header
        assert result.startswith("---\ntitle: linear\n---\ngraph TD\n")
        assert '(("start"))' in result

        # Check plain node definitions
        assert '"add_one"' in result
        assert '"double"' in result
        assert '"stringify"' in result

        # Check start edge to root task with input type
        assert "_start_ -->|NumberInput| add_one" in result

        # Check edges labeled with output types
        assert "add_one -->|NumberOutput| double" in result
        assert "double -->|NumberOutput| stringify" in result

        # Check end node and edge from sink task
        assert '(("end"))' in result
        assert "stringify -->|StringOutput| _end_" in result


class TestFanInDAG:
    def test_fan_in_edges_have_labels(self) -> None:
        wf = (
            Workflow.builder("text_analysis")
            .add_task(WordStats)
            .add_task(Keywords)
            .add_task(
                BuildReport,
                depends_on={"stats": WordStats, "keywords": Keywords},
            )
            .build()
        )
        result = wf.to_mermaid()

        # Check title and header
        assert result.startswith("---\ntitle: text_analysis\n---\ngraph TD\n")
        assert '(("start"))' in result

        # Check plain node definitions
        assert '"word_stats"' in result
        assert '"keywords"' in result
        assert '"build_report"' in result

        # Check start edges to root tasks with input type
        assert "_start_ -->|TextInput| word_stats" in result
        assert "_start_ -->|TextInput| keywords" in result

        # Check fan-in edges with field: type labels
        assert "keywords -->|keywords: KeywordsOutput| build_report" in result
        assert "word_stats -->|stats: WordStatsOutput| build_report" in result

        # Check end node and edge from sink task
        assert '(("end"))' in result
        assert "build_report -->|Report| _end_" in result

    def test_all_edges_labeled(self) -> None:
        wf = (
            Workflow.builder("text_analysis")
            .add_task(WordStats)
            .add_task(Keywords)
            .add_task(
                BuildReport,
                depends_on={"stats": WordStats, "keywords": Keywords},
            )
            .build()
        )
        result = wf.to_mermaid()
        lines = result.strip().splitlines()
        edge_lines = [line for line in lines if "-->" in line]
        # All edges should be labeled
        for line in edge_lines:
            assert "-->|" in line


class TestFieldRouting:
    """Tests for Mermaid edges with output field routing."""

    def test_tuple_dep_edge_label(self) -> None:
        from pydantic import BaseModel

        from tests.conftest import Double, NumberInput, NumberOutput

        class MultiOut(BaseModel):
            stats: NumberOutput
            other: NumberOutput

        class Producer(Task[NumberInput, MultiOut]):
            name = "producer"

            def run(self, input: NumberInput, ctx: ExecutionContext) -> MultiOut:
                return MultiOut(stats=NumberOutput(value=0), other=NumberOutput(value=0))

        wf = (
            Workflow.builder("field_viz")
            .add_task(Producer)
            .add_task(Double, depends_on=(Producer, "stats"))
            .build()
        )
        result = to_mermaid(wf)

        # Edge should show .stats: NumberOutput
        assert "producer -->|.stats: NumberOutput| double" in result

    def test_fan_in_with_field_ref_edge_label(self) -> None:
        from pydantic import BaseModel

        from tests.conftest import (
            AddOneB,
            FanInTask,
            NumberInput,
            NumberOutput,
        )

        class MultiOut(BaseModel):
            a: NumberOutput
            b: NumberOutput

        class Producer(Task[NumberInput, MultiOut]):
            name = "producer"

            def run(self, input: NumberInput, ctx: ExecutionContext) -> MultiOut:
                return MultiOut(a=NumberOutput(value=0), b=NumberOutput(value=0))

        wf = (
            Workflow.builder("mixed_viz")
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
        result = to_mermaid(wf)

        # Field-ref edge: "a: .a: NumberOutput"
        assert "producer -->|a: .a: NumberOutput| fan_in_task" in result
        # Whole-output edge: "b: NumberOutput"
        assert "add_one_b -->|b: NumberOutput| fan_in_task" in result


class TestSingleTask:
    def test_single_task_start_and_end_edges(self) -> None:
        wf = Workflow("single", [WordStats])
        result = to_mermaid(wf)

        assert result.startswith("---\ntitle: single\n---\ngraph TD\n")
        assert '(("start"))' in result
        assert '(("end"))' in result
        assert '"word_stats"' in result

        # Start -> task and task -> end
        assert "_start_ -->|TextInput| word_stats" in result
        assert "word_stats -->|WordStatsOutput| _end_" in result

        # Exactly two edges
        lines = result.strip().splitlines()
        edge_lines = [line for line in lines if "-->" in line]
        assert len(edge_lines) == 2


# --- Module-level alias for generic type alias resolution test ---

WrappedStr = ObjectModel[str]


class ProduceWrapped(Task[TextInput, WrappedStr]):
    name = "produce_wrapped"

    def run(self, input: TextInput, ctx: ExecutionContext) -> WrappedStr:
        return WrappedStr(value=input.text)


class ConsumeWrapped(Task[WrappedStr, Report]):
    name = "consume_wrapped"

    def run(self, input: WrappedStr, ctx: ExecutionContext) -> Report:
        return Report(summary=input.value)


class TestGenericAliasResolution:
    """Tests that module-level type aliases resolve to their alias name."""

    def test_alias_resolved_in_edge_labels(self) -> None:
        wf = (
            Workflow.builder("alias_viz")
            .add_task(ProduceWrapped)
            .add_task(ConsumeWrapped, depends_on=ProduceWrapped)
            .build()
        )
        result = to_mermaid(wf)

        # Edge should use alias name "WrappedStr", not "ObjectModel[str]"
        assert "produce_wrapped -->|WrappedStr| consume_wrapped" in result
        assert "ObjectModel" not in result

    def test_alias_fallback_without_context(self) -> None:
        """Without context_cls, generic types fall back to escaped brackets."""
        from taskmaestro.visualization import _safe_type_name

        # No context class — can't scan any module, uses HTML escaping
        result = _safe_type_name(WrappedStr)
        assert "ObjectModel" in result
        assert "&lsaquo;" in result

    def test_alias_fallback_no_match_in_module(self) -> None:
        """Generic type not aliased in the context module uses escaped brackets."""
        from taskmaestro.visualization import _safe_type_name

        # ObjectModel[int] is not assigned to any name in this module
        DynamicType = ObjectModel[int]
        result = _safe_type_name(DynamicType, ProduceWrapped)
        assert "&lsaquo;" in result


class TestConfigFieldsVisualization:
    """Tests for JobConfiguration node and dashed edges in Mermaid output."""

    def test_config_fields_add_job_config_node(self) -> None:
        """Workflow with config_fields shows _job_config_ node."""
        from tests.conftest import AddOne, MergeTask

        wf = (
            Workflow.builder("viz_cfg")
            .add_task(AddOne)
            .add_task(
                MergeTask,
                depends_on=AddOne,
                config_fields=["label"],
            )
            .build()
        )
        result = to_mermaid(wf)

        # Job config node present
        assert '_job_config_[("JobConfiguration")]' in result
        # Dashed edge to configured task
        assert "_job_config_ -.->|label| merge_task" in result

    def test_config_fields_root_task_no_start_edge(self) -> None:
        """Root task with config_fields should NOT have a _start_ edge."""
        from tests.conftest import ConfigOnlyTask

        wf = (
            Workflow.builder("viz_root_cfg")
            .add_task(ConfigOnlyTask, config_fields=["path", "count"])
            .build()
        )
        result = to_mermaid(wf)

        # No orphan start node: JobConfiguration is the workflow's source.
        assert "_start_" not in result
        # The job config node and dashed edge are present.
        assert '_job_config_[("JobConfiguration")]' in result
        assert "_job_config_ -.->|" in result

    def test_no_config_fields_no_extra_node(self) -> None:
        """Workflow without config_fields has no _job_config_ node."""
        wf = Workflow("no_cfg", [WordStats])
        result = to_mermaid(wf)

        assert "_job_config_" not in result
        assert "-.->|" not in result

    def test_multiple_configured_tasks(self) -> None:
        """Multiple tasks with config_fields all get dashed edges."""
        from tests.conftest import (
            AddOne,
            ConfigOnlyTask,
            MergeTask,
        )

        wf = (
            Workflow.builder("multi_cfg", result_task=MergeTask)
            .add_task(ConfigOnlyTask, name="root_cfg", config_fields=["path", "count"])
            .add_task(AddOne)
            .add_task(
                MergeTask,
                depends_on=AddOne,
                config_fields=["label"],
            )
            .build()
        )
        result = to_mermaid(wf)

        assert '_job_config_[("JobConfiguration")]' in result
        # Dashed edges to both configured tasks
        assert "_job_config_ -.->|label| merge_task" in result
        assert "_job_config_ -.->|count, path| root_cfg" in result


# --- workflow_task subgraph tests ---


class TestWorkflowTaskSubgraph:
    """Tests for expanding workflow_task nodes as Mermaid subgraphs."""

    def _build_inner_outer(self) -> tuple:
        """Build a simple inner+outer workflow pair for testing."""
        from tests.conftest import AddOne, Double, Stringify

        inner_wf = Workflow("inner", [AddOne, Double])

        from taskmaestro import workflow_task

        WrappedTask = workflow_task(inner_wf, name="wrapped")

        outer_wf = (
            Workflow.builder("outer")
            .add_task(WrappedTask)
            .add_task(Stringify, depends_on=WrappedTask)
            .build()
        )
        return inner_wf, WrappedTask, outer_wf

    def test_subgraph_block_present(self) -> None:
        """Subgraph block with correct label appears in output."""
        _inner, _task, outer = self._build_inner_outer()
        result = to_mermaid(outer)

        assert 'subgraph wrapped["wrapped"]' in result
        assert "end" in result

    def test_inner_nodes_prefixed(self) -> None:
        """Inner nodes are prefixed with wrapper name and have clean labels."""
        _inner, _task, outer = self._build_inner_outer()
        result = to_mermaid(outer)

        assert 'wrapped__add_one["add_one"]' in result
        assert 'wrapped__double["double"]' in result

    def test_inner_edges_present(self) -> None:
        """Inner edges exist within the subgraph."""
        _inner, _task, outer = self._build_inner_outer()
        result = to_mermaid(outer)

        assert "wrapped__add_one -->|NumberOutput| wrapped__double" in result

    def test_outer_edges_redirect_to_inner_root(self) -> None:
        """Incoming outer edges connect to the inner root node."""
        _inner, _task, outer = self._build_inner_outer()
        result = to_mermaid(outer)

        # Start edge should go to inner root (add_one), not wrapper
        assert "_start_ -->|NumberInput| wrapped__add_one" in result
        # Should NOT have edge to plain "wrapped"
        assert "_start_ -->|NumberInput| wrapped\n" not in result

    def test_outer_edges_redirect_from_inner_result(self) -> None:
        """Outgoing outer edges come from the inner result node."""
        _inner, _task, outer = self._build_inner_outer()
        result = to_mermaid(outer)

        # Edge from inner result (double) to stringify
        assert "wrapped__double -->|NumberOutput| stringify" in result

    def test_non_workflow_task_nodes_normal(self) -> None:
        """Non-workflow-task nodes render as normal nodes."""
        _inner, _task, outer = self._build_inner_outer()
        result = to_mermaid(outer)

        assert 'stringify["stringify"]' in result
        assert "stringify -->|StringOutput| _end_" in result

    def test_outer_edges_skip_mapped_inner_root(self) -> None:
        """A mapped inner root is fed by config, so edges enter at the input root."""
        from taskmaestro import JobConfiguration, TaskMap
        from tests.conftest import AddOne, NumberInput, NumberOutput

        class ItemInput(BaseModel):
            key: str
            value: int

        class AMapped(Task[ItemInput, NumberOutput]):
            name = "a_mapped"  # sorts before the input root

            def run(self, input: ItemInput, ctx: ExecutionContext) -> NumberOutput:
                return NumberOutput(value=input.value)  # pragma: no cover - never run

        class CombineInput(BaseModel):
            mapped: dict[str, NumberOutput]
            entry: NumberOutput

        class Combine(Task[CombineInput, NumberOutput]):
            name = "combine"

            def run(self, input: CombineInput, ctx: ExecutionContext) -> NumberOutput:
                return input.entry  # pragma: no cover - never run

        inner = (
            Workflow.builder("inner")
            .add_task(AMapped, mapped_over=TaskMap("items", "key", "value"))
            .add_task(AddOne)
            .add_task(Combine, depends_on={"mapped": AMapped, "entry": AddOne})
            .build()
        )
        wrapped = inner.as_task(
            name="wrapped",
            job_configuration=JobConfiguration({"a_mapped": {"items": {"x": 1}}}),
        )

        class Source(Task[NumberInput, NumberInput]):
            name = "source"

            def run(self, input: NumberInput, ctx: ExecutionContext) -> NumberInput:
                return input  # pragma: no cover - never run

        outer = Workflow("outer", [Source, wrapped])
        result = to_mermaid(outer)

        assert "source -->|NumberInput| wrapped__add_one" in result
        assert "source -->|NumberInput| wrapped__a_mapped" not in result

    def test_three_task_inner_workflow_subgraph(self) -> None:
        """workflow_task wrapping a 3-task chain renders all inner nodes/edges."""
        from tests.conftest import AddOne, Double, Stringify

        inner_wf = Workflow("chain", [AddOne, Double, Stringify])

        from taskmaestro import workflow_task

        WrappedChain = workflow_task(inner_wf, name="chain_task")

        outer_wf = Workflow("outer_chain", [WrappedChain])
        result = to_mermaid(outer_wf)

        # Subgraph present
        assert 'subgraph chain_task["chain_task"]' in result

        # All three inner nodes prefixed
        assert 'chain_task__add_one["add_one"]' in result
        assert 'chain_task__double["double"]' in result
        assert 'chain_task__stringify["stringify"]' in result

        # Inner edges within subgraph
        assert "chain_task__add_one -->|NumberOutput| chain_task__double" in result
        assert "chain_task__double -->|NumberOutput| chain_task__stringify" in result

        # Outer start edge redirects to inner root
        assert "_start_ -->|NumberInput| chain_task__add_one" in result

        # Outer end edge from inner result
        assert "chain_task__stringify -->|StringOutput| _end_" in result


class TestDisplayNames:
    def test_title_and_node_labels_use_display_names(self) -> None:
        from tests.conftest import AddOne, Double

        wf = (
            Workflow.builder("wf", display_name="My: flow")
            .add_task(AddOne, display_name='Add "one" <fast>')
            .add_task(Double, depends_on=AddOne)
            .build()
        )
        result = to_mermaid(wf)

        assert result.startswith('---\ntitle: "My: flow"\n---\n')
        assert 'add_one["Add #quot;one#quot; #lt;fast#gt;"]' in result
        assert 'double["double"]' in result
        assert "_start_ -->|NumberInput| add_one" in result

    def test_plain_display_name_title_is_not_quoted(self) -> None:
        from tests.conftest import AddOne

        wf = Workflow("wf", [AddOne], display_name="Text analysis (v2)")
        assert to_mermaid(wf).startswith("---\ntitle: Text analysis (v2)\n---\n")

    @pytest.mark.parametrize("title", ["- foo", "-", "null", "true", "yes", "123", "1.5"])
    def test_title_yaml_special_values_are_quoted(self, title: str) -> None:
        import yaml

        from tests.conftest import AddOne

        wf = Workflow("wf", [AddOne], display_name=title)
        front_matter = to_mermaid(wf).split("---\n")[1]
        assert yaml.safe_load(front_matter) == {"title": title}

    def test_subgraph_and_inner_nodes_use_display_names(self) -> None:
        from tests.conftest import AddOne, Double

        inner = (
            Workflow.builder("inner", display_name="Inner flow")
            .add_task(AddOne, display_name="Increment")
            .add_task(Double, depends_on=AddOne)
            .build()
        )
        outer = Workflow.builder("outer").add_task(inner.as_task(name="wrapped")).build()
        result = to_mermaid(outer)

        assert 'subgraph wrapped["Inner flow"]' in result
        assert 'wrapped__add_one["Increment"]' in result
