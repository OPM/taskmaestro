"""Print the sample input path of a demo: ``python -m taskmaestro.demo_workflows map``."""

from __future__ import annotations

import sys

from . import DEMO_NAMES, input_path


def main(argv: list[str]) -> int:
    if len(argv) != 1 or argv[0] not in DEMO_NAMES:
        print(f"usage: python -m taskmaestro.demo_workflows {{{'|'.join(DEMO_NAMES)}}}")
        return 2
    print(input_path(argv[0]))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
