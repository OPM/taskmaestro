"""Demo: ``collect()`` gathers several task outputs into one keyed input field.

LoadPackage ─┬─ RunTests ──┐
             ├─ RunLint ───┼─ collect ── ValidateRelease
             └─ CheckTypes ┘
"""

from __future__ import annotations

from pydantic import BaseModel

from taskmaestro import ExecutionContext, Task, Workflow, collect


class PackageInput(BaseModel):
    name: str
    version: str
    files: dict[str, str]


class Package(BaseModel):
    name: str
    version: str
    files: dict[str, str]


class CheckResult(BaseModel):
    passed: bool
    message: str


class ValidateInput(BaseModel):
    package: Package
    checks: dict[str, CheckResult]


class Verdict(BaseModel):
    package: str
    passed: bool
    summary: dict[str, str]


class LoadPackage(Task[PackageInput, Package]):
    name = "load_package"
    display_name = "Load package"

    def run(self, input: PackageInput, ctx: ExecutionContext) -> Package:
        return Package(**input.model_dump())


def _check(package: Package, marker: str, ok: str, bad: str) -> CheckResult:
    offenders = [name for name, content in package.files.items() if marker in content]
    return CheckResult(
        passed=not offenders, message=ok if not offenders else f"{bad}: {', '.join(offenders)}"
    )


class RunTests(Task[Package, CheckResult]):
    name = "run_tests"
    display_name = "Run tests"

    def run(self, input: Package, ctx: ExecutionContext) -> CheckResult:
        return _check(input, "FAIL_TEST", "All tests passed", "Test failures in")


class RunLint(Task[Package, CheckResult]):
    name = "run_lint"
    display_name = "Run linter"

    def run(self, input: Package, ctx: ExecutionContext) -> CheckResult:
        return _check(input, "\t", "No lint errors", "Tabs found in")


class CheckTypes(Task[Package, CheckResult]):
    name = "check_types"
    display_name = "Check types"

    def run(self, input: Package, ctx: ExecutionContext) -> CheckResult:
        return _check(input, "# type: ignore", "Type checks passed", "Unchecked types in")


class ValidateRelease(Task[ValidateInput, Verdict]):
    name = "validate_release"
    display_name = "Validate release"

    def run(self, input: ValidateInput, ctx: ExecutionContext) -> Verdict:
        return Verdict(
            package=f"{input.package.name} {input.package.version}",
            passed=all(result.passed for result in input.checks.values()),
            summary={name: result.message for name, result in input.checks.items()},
        )


def _build() -> Workflow:
    builder = Workflow.builder(
        "demo_collect",
        display_name="Release checks",
        description="Run tests, lint and type checks on a package and validate the release.",
    )
    package = builder.task(LoadPackage, config_fields=["name", "version", "files"])
    tests = builder.task(RunTests, depends_on=package)
    lint = builder.task(RunLint, depends_on=package)
    types = builder.task(CheckTypes, depends_on=package)
    builder.task(
        ValidateRelease,
        package=package,
        checks=collect(tests=tests, lint=lint, types=types),
    )
    return builder.build()


workflow = _build()
