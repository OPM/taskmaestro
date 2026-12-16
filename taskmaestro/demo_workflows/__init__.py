"""Small workflows that ship with taskmaestro to demonstrate its features.

They are registered in the ``taskmaestro.workflows`` entry-point group with a
``demo.`` prefix, so ``taskmaestro workflow list`` shows them. Each has a sample
input file under ``inputs/``; run one with

    taskmaestro run demo.map --input "$(python -m taskmaestro.demo_workflows map)"
"""

from __future__ import annotations

from importlib import resources
from pathlib import Path

DEMO_NAMES = (
    "conditional_if",
    "conditional_switch",
    "collect",
    "map",
    "nested",
    "enums",
)


def input_path(name: str) -> Path:
    """Return the path of the sample input file for a demo (e.g. ``"map"``)."""
    if name not in DEMO_NAMES:
        raise ValueError(f"Unknown demo '{name}'; expected one of {', '.join(DEMO_NAMES)}")
    return Path(str(resources.files(__package__) / "inputs" / f"{name}.yaml"))
