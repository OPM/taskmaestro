"""The bundled demo workflows are registered, valid, and runnable."""

from __future__ import annotations

import runpy
from pathlib import Path

import pytest

from taskmaestro.demo_workflows import DEMO_NAMES, input_path
from taskmaestro.demo_workflows.__main__ import main as demo_main
from taskmaestro.discovery import load_registry
from taskmaestro.job import JobStatus
from taskmaestro.yaml_config import load_registered_workflow


def test_all_demos_are_registered() -> None:
    registry = load_registry()
    assert not [problem for problem in registry.problems if problem.name.startswith("demo.")]
    assert {f"demo.{name}" for name in DEMO_NAMES} <= set(registry.workflows)


@pytest.mark.parametrize("name", DEMO_NAMES)
def test_demo_runs_with_sample_input(name: str) -> None:
    loaded = load_registered_workflow(f"demo.{name}", input_path(name))
    assert loaded.run().status == JobStatus.COMPLETED


def test_unknown_demo_input_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown demo"):
        input_path("nope")


@pytest.mark.parametrize(
    ("name", "config", "expected"),
    [
        ("conditional_if", "load_order: {order_id: A, customer: B, amount: 5}", "auto"),
        (
            "conditional_switch",
            "load_parcel: {parcel_id: P, weight_kg: 200, destination: X}",
            "HeavyHaul",
        ),
        (
            "conditional_switch",
            "load_parcel: {parcel_id: P, weight_kg: 2, destination: X}",
            "PostNord",
        ),
    ],
)
def test_conditional_demo_other_branches(
    tmp_path: Path, name: str, config: str, expected: str
) -> None:
    input_file = tmp_path / "input.yaml"
    input_file.write_text(config, encoding="utf-8")
    job = load_registered_workflow(f"demo.{name}", input_file).run()
    assert expected in job.result.model_dump_json()


def test_module_main_prints_input_path(capsys: pytest.CaptureFixture[str]) -> None:
    assert demo_main(["map"]) == 0
    assert capsys.readouterr().out.strip() == str(input_path("map"))
    assert demo_main(["nope"]) == 2
    assert "usage" in capsys.readouterr().out


@pytest.mark.filterwarnings("ignore:.*found in sys.modules:RuntimeWarning")
def test_module_is_runnable() -> None:
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_module("taskmaestro.demo_workflows", run_name="__main__", alter_sys=True)
    assert exit_info.value.code == 2
