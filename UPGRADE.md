# DishBot package-layout update

The ZIP contains the mentor-revised source snapshot and an optional Windows PowerShell
upgrade script. The script is outside the application so it is not an extra project module.

## Existing working Windows checkout (recommended)

1. Stop the DishBot server. Ensure no tests or ingestion jobs are running.
2. Extract the entire ZIP to a new directory outside your original project.
3. Open PowerShell in that extracted directory and run:

```powershell
.\apply_refactor.ps1 -ProjectPath "C:\Users\Pavan sai teja\Music\dishbot_claude_bge\dishbot_claude"
```

If your actual folder is different, substitute its path. The script asks for confirmation
before moving any code. It keeps an external backup of old sources, tests and README.
It preserves `.git`, `.env`, `.venv`, the existing lock, data, persisted indexes and
all MongoDB contents. It does not push anything to GitHub.

If you made additional edits since sending the source archive, compare them with the
backup and merge relevant changes before deleting that backup. The original archive
and retrieval patch were the source for this refactor.

After upgrading, run the following from the old project root:

```powershell
uv run python -m pytest -v
uv run python -m app.ingestion.retrieval_check
uv run python -m app.core.model_provider --check
uv run python main.py
```

The provider check uses a small paid Claude request. Start MongoDB and Phoenix as before.
No rebuild is required solely because modules have moved, since the model and root-level
index paths are unchanged. If the indexes are missing or incompatible, use
`uv run python -m app.ingestion.pipeline --rebuild`.

When satisfied, review your Git changes and ensure `.env`, restricted knowledge data,
model weights, caches and storage artifacts are not being published.

## Fresh copy

Alternatively open the included `dishbot_refactored` folder in VS Code and follow its README.
The archive's lock is the original migration lock, so use the working laptop lock if
available or run `uv lock` and `uv sync` to resolve it; do not downgrade the working
lock when performing an in-place upgrade. No secret or generated vector indexes are
included.

## What changed

- Python modules are organized into `app/core`, `app/api/v1`, `app/schemas`,
  `app/database`, `app/agents` and `app/ingestion`.
- All nine former node modules are consolidated into `app/agents/nodes.py`.
- The supervisor and specialized logical workflow steps remain distinct because the
  assignment requires a supervisor–worker architecture.
- Root `main.py` still starts the application. Endpoint URLs and the response
  contract are unchanged. The public `POST /chat` request now contains only
  `message` and `user_id`; the application generates a stable internal
  conversation ID for the user.
- Existing named conversation documents and recharge history remain untouched.
  Each user begins a new canonical conversation under the new contract; old pending
  recharges cannot be implicitly approved through the revised endpoint.
- Import paths, CLI commands, tests, and README documentation are updated.
- Existing source prompts, node logic, MongoDB collections, model configuration and
  recharge approval gate are preserved.

## Verification status

Source syntax, internal import targets, original node function/prompt equivalence,
configuration root paths, schema validation, public route declarations and workflow
step signatures were checked. Original data and dependency declarations are unchanged.
The revised request schema and routing of the generated internal ID were checked using a local FastAPI smoke test with stubbed service dependencies. The full pytest run and real services must be verified on your laptop: the editing
environment lacks the Python 3.11 runtime and project dependencies, and its runtime
download timed out. Baseline results in the README apply to the pre-refactor version.
