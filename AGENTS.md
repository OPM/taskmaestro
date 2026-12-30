# AGENTS.md

Typed DAG task workflow library with Pydantic models, lifecycle hooks, and fail-fast semantics.

For a runnable CLI/YAML example and the validate → graph → run loop, see [docs/agent-quickstart.md](docs/agent-quickstart.md). Run its commands from the repository root.

## Commands

```bash
source .venv/bin/activate          # activate venv
pip install -e ".[dev]"            # install with dev deps
pytest -v                          # run tests
ruff check taskmaestro/ tests/ examples/ # lint
ruff format taskmaestro/ tests/ examples/ # format
mypy taskmaestro               # type check (strict mode)
```

## Architecture

| File | Responsibility |
|---|---|
| `taskmaestro/exceptions.py` | Exception hierarchy (no internal deps) |
| `taskmaestro/context.py` | `ExecutionContext` with correlation ID, logger, scratch dir, service registry |
| `taskmaestro/task.py` | `Task[I, O]` ABC, type introspection (`get_input_type`, `get_output_type`), optional per-class `display_name` (not inherited) |
| `taskmaestro/workflow.py` | `Workflow` (linear + DAG), `WorkflowBuilder`, validation (cycles, types, fan-in); `workflow_inputs()` (unconnected required `ObjectModel` fields without a value come from the job input, merged by name; other config fields are in `config_inputs`, with their value as default, named `<task>_<field>` when not unique; both are the wrapper's inputs when nested) |
| `taskmaestro/dependencies.py`, `taskmaestro/mapping.py` | Task handles (incl. guard sugar `on`/`otherwise`/`if_true`/`if_false`), output references, `collect()`, `first_of()`, mapped-task configuration |
| `taskmaestro/conditions.py` | `SwitchTask[I, L]`/`ConditionTask[I]` (label in a `Branch` output), `Condition` (unresolved `when=`), `Guard` (resolved), `when()`, `ContextFlag` (condition on a context value; `Runner.run` checks configured keys are registered before running) |
| `taskmaestro/condition_tasks.py` | Ready-made conditions registered as `condition.*` task entry points: `Compare`, `IsTrue`, `PathExists` |
| `taskmaestro/scripts.py` | Built-in subprocess tasks `taskmaestro.python` (`PythonScript`) and `taskmaestro.command` (`Command`), `ScriptOutput`; JSON exchange via `TASKMAESTRO_INPUT`/`TASKMAESTRO_OUTPUT` (see `docs/script-tasks.md`) |
| `taskmaestro/workflow_task.py` | Nested workflows wrapped as tasks |
| `taskmaestro/yaml_config.py` | YAML parsing, task imports, workflow and input validation; `load_registered_workflow` pairs an entry-point workflow with an input file |
| `taskmaestro/cli.py`, `taskmaestro/discovery.py` | CLI (`run`, `validate`, `graph`, `tasks list/describe`, `workflow list/describe`; workflow arguments accept a YAML path or a registered workflow name), plugin entry-point discovery (`load_registry` collects broken entry points instead of raising) |
| `taskmaestro/introspection.py` | Public JSON helpers: `describe_workflow`, `describe_yaml_workflow`, `describe_registered_workflow`, `task_descriptor`, `TaskSchemaGenerator` (subclass and override `type_annotations` to add schema keys), `jsonable`, `error_payload` |
| `taskmaestro/definition.py` | Editable graph form of workflow YAML: `load_definition`, `definition_from_workflow`, `write_definition` (atomic, optional `.bak`, `value_filter`, `source_dir` rebases nested paths); nested `workflow:` entries are nodes with task id `workflow:<path>` (`nested_task_id`, `nested_task_type`, errors in `task_type_errors`); `as_task()` wrappers in `definition_from_workflow` get task id `python-workflow:<name>` and stay read-only; raises `DefinitionError` |
| `taskmaestro/demo_workflows/` | Bundled `demo.*` workflows (conditionals, collect, map, nested, enums) registered as `taskmaestro.workflows` entry points, with sample inputs under `inputs/`; `python -m taskmaestro.demo_workflows <name>` prints an input path |
| `taskmaestro/job.py` | `Job[C]`, `JobStatus`, `TaskStatus`, `TaskResult` dataclass |
| `taskmaestro/runner.py` | `Runner` — topological execution, timeout via `signal.alarm`, hook dispatch |
| `taskmaestro/hooks/base.py` | `Event` StrEnum, `Hook` protocol, `BaseHook` no-op base |
| `taskmaestro/hooks/logging.py` | `LoggingHook` — logs events via `logging` module |
| `taskmaestro/hooks/timing.py` | `TimingHook` — records durations via `time.monotonic()` |
| `taskmaestro/hooks/persistence.py` | `ResultPersistenceHook` — writes `{task_name}.json` per task |

## Key Patterns

- **Type introspection**: Walk MRO via `__orig_bases__` + `typing.get_args()` to extract concrete `I`/`O` types
- **Fan-in**: Downstream task input model fields mapped to upstream outputs via `model_fields` (Pydantic v2)
- **Timeouts**: `signal.setitimer`/`SIGALRM` (Unix only, main thread); gracefully warns if unavailable. All armed timeouts go through the process-wide `_AlarmScheduler`, which always arms the nearest expiry, so nested runs (`workflow_task`) cannot cancel or extend an enclosing run's timeouts
- **Hook error swallowing**: `_emit()` wraps each hook call in try/except, reports via `warnings.warn(..., HookError, source=exc)` — message includes `repr(exc)`; `HookError` subclasses `UserWarning` so it can be filtered or escalated
- **Inner-workflow failures**: `workflow_task` raises `WorkflowTaskError` (a `TaskExecutionError`) carrying `inner_job` and chaining the original exception via `__cause__`; `Job.exception` keeps the raw exception alongside `Job.error`
- **Conditional branches**: a `when=` guard is a control edge (ordering + predicate, no data); guard sources count as upstreams for topo order, cycles and sinks. A task that is not run gets `TaskStatus.SKIPPED` + `skip_reason` and `on_task_skip(job, task_name, reason)` (no `task_start`). Skips propagate through plain deps; `collect()` drops skipped members; `first_of` takes the first member that ran; a skipped result task fails the job with `ResultTaskSkippedError`. Every switch label needs an `on()` or `otherwise()`
- **Script tasks**: `inputs` is `dict[str, Any]`, wired with a keyed `collect`; subprocesses only (no in-process mode). Relative paths resolve against the process CWD. Failures raise `ScriptError` (a `TaskExecutionError`)
- **Collection flattening**: validation assigns each `collect` member a mode stored in `CollectionRef.member_modes`. An element-type match is an `item` (this check runs first). Otherwise a member producing `list[T]` (list collections only) or `dict[str, T]` is spread into the collection. A bare mapped task is rewritten to `(task, "root")`. Duplicate keys in a keyed merge raise `CollectionKeyConflictError` at runtime
- **Display names**: `display_name` is a cosmetic label on task classes, task instances (`add_task(display_name=)`, YAML) and workflows; resolution is instance → class → `name` (`Workflow.task_display_name`, `Workflow.title`). It is never used for references, input keys or result files. Workflows also take an optional `description` (YAML `workflow.description`, `Workflow(description=)`), reported as `""` when unset by `workflow describe` and the list commands. Introspection/CLI JSON report resolved values; definitions keep only explicit values (`null` when unset)
- **Validation order**: unique names → references → acyclic (DFS) → task maps → guards (incl. switch label coverage) → type chain (incl. `first_of`) → result task detection

## Testing Conventions

- Shared fixtures and reusable tasks/models in `tests/conftest.py`
- Tests organized by module in `tests/test_*.py`, including CLI, YAML, mapping, nested workflows, and discovery
- Timeout tests skip on non-Unix (no `signal.SIGALRM`)
- Use `RecordingHook` pattern to assert event sequences
