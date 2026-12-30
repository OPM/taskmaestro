"""Demo: a nested workflow. An inner DAG is wrapped as one task of an outer workflow.

Outer:  LoadText ── analyze_text (inner workflow) ── MakeReport
Inner:  Normalize ─┬─ CountWords ─┐
                   └─ CountLines ─┴─ Combine
"""

from __future__ import annotations

from pydantic import BaseModel

from taskmaestro import ExecutionContext, Task, Workflow


class TextInput(BaseModel):
    text: str


class Text(BaseModel):
    text: str


class WordCount(BaseModel):
    words: int


class LineCount(BaseModel):
    lines: int


class CombineInput(BaseModel):
    words: WordCount
    lines: LineCount


class Statistics(BaseModel):
    words: int
    lines: int


class Report(BaseModel):
    text: str


class LoadText(Task[TextInput, Text]):
    name = "load_text"

    def run(self, input: TextInput, ctx: ExecutionContext) -> Text:
        return Text(text=input.text)


class Normalize(Task[Text, Text]):
    name = "normalize"

    def run(self, input: Text, ctx: ExecutionContext) -> Text:
        return Text(text=input.text.strip())


class CountWords(Task[Text, WordCount]):
    name = "count_words"

    def run(self, input: Text, ctx: ExecutionContext) -> WordCount:
        return WordCount(words=len(input.text.split()))


class CountLines(Task[Text, LineCount]):
    name = "count_lines"

    def run(self, input: Text, ctx: ExecutionContext) -> LineCount:
        return LineCount(lines=len(input.text.splitlines()))


class Combine(Task[CombineInput, Statistics]):
    name = "combine"

    def run(self, input: CombineInput, ctx: ExecutionContext) -> Statistics:
        return Statistics(words=input.words.words, lines=input.lines.lines)


class MakeReport(Task[Statistics, Report]):
    name = "make_report"

    def run(self, input: Statistics, ctx: ExecutionContext) -> Report:
        return Report(text=f"{input.words} words on {input.lines} lines")


inner_workflow = (
    Workflow.builder(
        "text_statistics",
        display_name="Text statistics",
        description="Count the words and lines of a text.",
    )
    .add_task(Normalize)
    .add_task(CountWords, depends_on=Normalize)
    .add_task(CountLines, depends_on=Normalize)
    .add_task(Combine, depends_on={"words": CountWords, "lines": CountLines})
    .build()
)

AnalyzeText = inner_workflow.as_task(name="analyze_text")

workflow = (
    Workflow.builder(
        "demo_nested",
        display_name="Nested text report",
        description="Load a text, analyze it with a nested workflow and make a report.",
    )
    .add_task(LoadText, config_fields=["text"])
    .add_task(AnalyzeText, depends_on=LoadText)
    .add_task(MakeReport, depends_on=AnalyzeText)
    .build()
)
