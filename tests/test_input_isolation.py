"""Regression tests for mutable runtime configuration."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, field_validator

from taskmaestro import (
    EmptyConfig,
    ExecutionContext,
    Job,
    JobConfiguration,
    Runner,
    Task,
    Workflow,
)
from taskmaestro._config_copy import copy_config


class Settings(BaseModel):
    seen: list[str] = []
    handle: Any = None


class Input(BaseModel):
    key: str
    value: Settings
    settings: Settings
    tags: list[str]

    @field_validator("tags", mode="before")
    @classmethod
    def tag(cls, tags: list[str]) -> list[str]:
        tags.append("seen")
        return tags


class Output(BaseModel):
    seen: list[str]
    item_seen: list[str]
    tags: list[str]
    handle: Any


class Record(Task[Input, Output]):
    name = "record"

    def run(self, input: Input, ctx: ExecutionContext) -> Output:
        input.settings.seen.append(input.key)
        input.value.seen.append(input.key)
        return Output(
            seen=input.settings.seen,
            item_seen=input.value.seen,
            tags=input.tags,
            handle=input.settings.handle,
        )


class Opaque:
    def __deepcopy__(self, memo: dict[int, Any]) -> Opaque:
        raise AssertionError("runtime handles must pass through unchanged")


class Produce(Task[Settings, Settings]):
    name = "produce"

    def run(self, input: Settings, ctx: ExecutionContext) -> Settings:
        return input


class Consume(Task[Settings, Settings]):
    name = "consume"

    def run(self, input: Settings, ctx: ExecutionContext) -> Settings:
        return input


def test_mapped_items_and_jobs_do_not_share_runtime_config() -> None:
    builder = Workflow.builder("isolated")
    builder.map_task(
        Record, over="items", key_as="key", value_as="value", config_fields=["settings", "tags"]
    )
    workflow = builder.build()
    handle = Opaque()
    settings, value, tags = Settings(handle=handle), Settings(), []
    config = JobConfiguration(
        {"record": {"items": {"a": value, "b": value}, "settings": settings, "tags": tags}}
    )

    for _ in range(2):
        job = Runner().run(Job(workflow, EmptyConfig(), job_configuration=config))
        assert job.result is not None, job.error
        for key, item in job.result.root.items():
            assert item.seen == [key]
            assert item.item_seen == [key]
            assert item.tags == ["seen"]
            assert item.handle is handle
        assert settings.seen == value.seen == tags == []


def test_unmapped_task_does_not_mutate_nested_runtime_config() -> None:
    builder = Workflow.builder("isolated")
    builder.task(Record, config_fields=["key", "value", "settings", "tags"])
    settings, value, tags = Settings(), Settings(), []
    config = JobConfiguration(
        {"record": {"key": "a", "value": value, "settings": settings, "tags": tags}}
    )
    workflow = builder.build()
    for _ in range(2):
        job = Runner().run(Job(workflow, EmptyConfig(), job_configuration=config))
        assert job.result is not None, job.error
        assert job.result.seen == job.result.item_seen == ["a"]
        assert job.result.tags == ["seen"]
        assert settings.seen == value.seen == tags == []


def test_upstream_output_is_passed_by_reference() -> None:
    builder = Workflow.builder("unchanged")
    source = builder.task(Produce)
    builder.task(Consume, depends_on=source)
    settings = Settings()
    job = Runner().run(Job(builder.build(), settings))
    assert job.result is settings
    assert job.task_results[0].output is settings


def test_config_copy_preserves_aliases_cycles_and_opaque_objects() -> None:
    source: dict[str, Any] = {}
    raw = bytearray(b"x")
    opaque = Opaque()
    source["data"] = (raw, {opaque}, [source], frozenset({opaque}))
    source["same"] = raw

    copied = copy_config(source)
    payload, handles, cycle, frozen = copied["data"]
    assert copied is not source
    assert payload is copied["same"] and payload is not raw
    assert next(iter(handles)) is opaque
    assert next(iter(frozen)) is opaque
    assert cycle[0] is copied


class ValidatedSettings(Settings):
    @field_validator("seen", mode="before")
    @classmethod
    def note_validation(cls, seen: list[str]) -> list[str]:
        seen.append("validated")
        return seen


class ValidatedItem(Input):
    value: ValidatedSettings


class RecordValidated(Task[ValidatedItem, Output]):
    name = "validated"

    def run(self, input: ValidatedItem, ctx: ExecutionContext) -> Output:
        return Output(
            seen=input.settings.seen,
            item_seen=input.value.seen,
            tags=input.tags,
            handle=input.settings.handle,
        )


def test_map_preflight_does_not_mutate_raw_config_item() -> None:
    builder = Workflow.builder("isolated")
    builder.map_task(
        RecordValidated,
        over="items",
        key_as="key",
        value_as="value",
        config_fields=["settings", "tags"],
    )
    item: dict[str, list[str]] = {"seen": []}
    config = JobConfiguration(
        {"validated": {"items": {"a": item}, "settings": Settings(), "tags": []}}
    )
    job = Job(builder.build(), EmptyConfig(), job_configuration=config)
    assert item == {"seen": []}
    Runner().run(job)
    assert job.result is not None, job.error
    assert job.result.root["a"].item_seen == ["validated"]
    assert item == {"seen": []}
