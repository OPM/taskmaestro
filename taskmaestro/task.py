"""Task base class with typed inputs/outputs and type introspection."""

from __future__ import annotations

import inspect
import typing
from abc import ABC, abstractmethod
from typing import Any, Generic, TypeVar, get_args

from pydantic import BaseModel

from taskmaestro.context import ExecutionContext
from taskmaestro.exceptions import WorkflowDefinitionError

I = TypeVar("I", bound=BaseModel)
O = TypeVar("O", bound=BaseModel)


class Task(ABC, Generic[I, O]):
    """Base class for all tasks.

    Parameterized by input type I and output type O, both Pydantic models.
    """

    name: str
    #: Optional human-readable label; not inherited by subclasses.
    display_name: str | None = None
    timeout_seconds: float | None = None

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        if "name" not in cls.__dict__:
            cls.name = cls.__name__
        if "display_name" in cls.__dict__:
            check_display_name(cls.display_name, f"task class '{cls.__name__}'")
        else:
            cls.display_name = None

    @abstractmethod
    def run(self, input: I, ctx: ExecutionContext) -> O:
        """Execute the task. Receives validated input and context, returns validated output."""
        ...


def check_display_name(display_name: object, owner: str) -> None:
    """Raise WorkflowDefinitionError unless *display_name* is None or a non-blank string."""
    if display_name is None:
        return
    if not isinstance(display_name, str) or not display_name.strip():
        raise WorkflowDefinitionError(
            f"display_name of {owner} must be a non-empty string, got {display_name!r}"
        )


def check_description(description: object, owner: str) -> None:
    """Raise WorkflowDefinitionError unless *description* is None or a non-blank string."""
    if description is None:
        return
    if not isinstance(description, str) or not description.strip():
        raise WorkflowDefinitionError(
            f"description of {owner} must be a non-empty string, got {description!r}"
        )


def task_display_name(task_cls: type[Any]) -> str:
    """Return a task class's display name, falling back to its name."""
    display_name: str | None = getattr(task_cls, "display_name", None)
    name: str = getattr(task_cls, "name", task_cls.__name__)
    return display_name or name


def task_description(task_cls: type[Any]) -> str:
    """Return a task class's own docstring, or ``""``; docstrings are not inherited."""
    doc = task_cls.__dict__.get("__doc__")
    return inspect.cleandoc(doc) if isinstance(doc, str) else ""


def get_input_type(task_cls: type[Task[Any, Any]]) -> type[BaseModel]:
    """Extract the concrete input type (I) from a Task subclass.

    Checks for an inner ``Inputs`` class first, then falls back to
    generic type argument introspection.
    """
    inner: type[Any] | None = getattr(task_cls, "Inputs", None)
    if inner is not None and isinstance(inner, type) and issubclass(inner, BaseModel):
        return inner
    return _get_type_arg(task_cls, 0)


def get_output_type(task_cls: type[Task[Any, Any]]) -> type[BaseModel]:
    """Extract the concrete output type (O) from a Task subclass.

    Checks for an inner ``Outputs`` class first, then falls back to
    generic type argument introspection.
    """
    inner: type[Any] | None = getattr(task_cls, "Outputs", None)
    if inner is not None and isinstance(inner, type) and issubclass(inner, BaseModel):
        return inner
    return _get_type_arg(task_cls, 1)


def _get_type_arg(task_cls: type[Task[Any, Any]], index: int) -> type[BaseModel]:
    """Walk the MRO to find concrete type arguments for Task[I, O]."""
    for base in task_cls.__mro__:
        for orig_base in getattr(base, "__orig_bases__", ()):
            origin = typing.get_origin(orig_base)
            if origin is Task or (origin is not None and issubclass(origin, Task)):
                args = get_args(orig_base)
                if args and len(args) > index:
                    arg = args[index]
                    if isinstance(arg, type) and issubclass(arg, BaseModel):
                        return arg
                    if isinstance(arg, TypeVar):
                        continue
    raise TypeError(
        f"Cannot resolve type argument {index} for {task_cls.__name__}. "
        f"Ensure the class directly specifies concrete types in Task[I, O]."
    )
