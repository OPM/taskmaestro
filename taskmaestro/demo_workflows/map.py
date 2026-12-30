"""Demo: mapped execution. One task runs once per entry of a ``dict`` in the input file.

    LoadProject ── BuildTarget[*] ── Summarize

``BuildTarget`` runs for every entry of ``targets``; the key goes into
``target_name`` and the value into ``settings``. The outputs are aggregated into a
``dict`` keyed like ``targets``.
"""

from __future__ import annotations

from pydantic import BaseModel

from taskmaestro import ExecutionContext, Task, Workflow


class ProjectInput(BaseModel):
    name: str
    version: str


class Project(BaseModel):
    name: str
    version: str


class TargetSettings(BaseModel):
    operating_system: str
    architecture: str


class BuildInput(BaseModel):
    project: Project
    target_name: str
    settings: TargetSettings


class Artifact(BaseModel):
    target: str
    filename: str


class SummarizeInput(BaseModel):
    artifacts: dict[str, Artifact]


class Summary(BaseModel):
    count: int
    filenames: list[str]


class LoadProject(Task[ProjectInput, Project]):
    name = "load_project"

    def run(self, input: ProjectInput, ctx: ExecutionContext) -> Project:
        return Project(**input.model_dump())


class BuildTarget(Task[BuildInput, Artifact]):
    name = "build_target"

    def run(self, input: BuildInput, ctx: ExecutionContext) -> Artifact:
        settings = input.settings
        filename = (
            f"{input.project.name}-{input.project.version}-"
            f"{settings.operating_system}-{settings.architecture}.zip"
        )
        return Artifact(target=input.target_name, filename=filename)


class Summarize(Task[SummarizeInput, Summary]):
    name = "summarize"

    def run(self, input: SummarizeInput, ctx: ExecutionContext) -> Summary:
        return Summary(
            count=len(input.artifacts),
            filenames=[artifact.filename for artifact in input.artifacts.values()],
        )


def _build() -> Workflow:
    builder = Workflow.builder(
        "demo_map", description="Build every target of a project with a mapped task."
    )
    project = builder.task(LoadProject, config_fields=["name", "version"])
    builds = builder.map_task(
        BuildTarget,
        name="build_targets",
        project=project,
        over="targets",
        key_as="target_name",
        value_as="settings",
        error_mode="collect_all",
    )
    builder.task(Summarize, artifacts=builds)
    return builder.build()


workflow = _build()
