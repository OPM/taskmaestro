"""Demo: Enum, Literal and ``dict`` input fields.

The workflow editor shows a single Enum or Literal field as a combo box, a list
of them as a check box list and a ``dict[str, Path]`` as a table of keys and values.
"""

from __future__ import annotations

from enum import IntEnum, StrEnum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from taskmaestro import ExecutionContext, Task, Workflow


class Color(StrEnum):
    """A string Enum."""

    RED = "red"
    GREEN = "green"
    BLUE = "blue"


class Level(IntEnum):
    """An integer Enum."""

    LOW = 1
    MEDIUM = 2
    HIGH = 3


class Choices(BaseModel):
    """One field of each kind the workflow editor shows as a choice."""

    # Combo boxes
    result_type: Literal["STATIC_NATIVE", "DYNAMIC_NATIVE", "GENERATED"]
    color: Color
    level: Level
    mode: Literal["fast", "accurate"] | None = None

    # Check box lists
    tags: list[Literal["oil", "gas", "water"]]
    colors: list[Color]
    levels: list[Level] = [Level.LOW]

    # Table of keys and values
    files: dict[str, Path] = {}


class Summary(BaseModel):
    """The selected values as text."""

    text: str


class DescribeChoices(Task[Choices, Summary]):
    """Report the selected values."""

    name = "describe_choices"

    def run(self, input: Choices, ctx: ExecutionContext) -> Summary:
        return Summary(text=input.model_dump_json())


workflow = (
    Workflow.builder("demo_enums", description="Describe enum choices passed as task input.")
    .add_task(
        DescribeChoices,
        config_fields=[
            "result_type",
            "color",
            "level",
            "mode",
            "tags",
            "colors",
            "levels",
            "files",
        ],
    )
    .build()
)
