# DishBot - Agentic Support System for DishTV (Assignment 2)

A Supervisor-Worker (hub-and-spoke) chatbot built with **LlamaIndex Workflows**, **Anthropic Claude Haiku 5.5 + local BGE-small**
(`claude-haiku-5-5` + `BAAI/bge-small-en-v1.5`), **MongoDB**, **FastAPI** and **Arize Phoenix**.
A Supervisor LLM classifies each message into one of six intents and hands it to a specialised worker.

> Demo project. The API has **no authentication**: keep it on `127.0.0.1`. Recharges and support tickets are **mock/simulated**.

## Approved changes to the assignment
1. LlamaIndex Workflow instead of LangGraph.
2. `main.py` is the entry point (7 lines); the FastAPI app lives in `app.py`.
3. `uv` manages dependencies; `requirements.txt` is generated with `uv export`.
4. Claude handles all agent LLM operations. The open-source BGE-small embedding model runs locally on CPU; no paid embedding API or local generative LLM.
5. Only three endpoints: `GET /health`, `POST /rag/retrieve`, `POST /chat`.
6. Persistent local vector indexes (LlamaIndex `storage/`) instead of a separate vector database.

## Project structure
```
main.py            entry point (uvicorn on 127.0.0.1:8000)
app.py             FastAPI app, 3 endpoints, Anthropic/Mongo error -> HTTP status mapping
config.py          all settings (.env)
model_provider.py  the ONLY place that creates the Claude LLM / local embedding model, classifies Anthropic errors, `--check`
usage.py           token usage + estimated cost per call / per request / cumulative
database.py        MongoDB repository (products, recharges, chats + state)
models.py          Pydantic V2 models: API, state, intents, recharge, index manifest
workflow.py        LlamaIndex Workflow + custom events
retrieval.py       vector retrieval (top 3), no LLM
tracing.py         Phoenix / OpenInference setup
nodes/             supervisor, products, rag, recharge, history, support (+ troubleshoot, general, common)
ingestion/         loaders, pipeline, vector_store, seed_data, retrieval_check   (kept as a folder: 5 focused files)
data/              raw/ (provided files), processed/techchefz_knowledge_base.txt, products.json
tests/             offline tests (fake LLM, fake embeddings, mongomock) + opt-in real Claude and BGE tests
```

## Architecture
```mermaid
flowchart TD
    U[POST /chat] --> S0[StartEvent]
    S0 --> L[load_state from MongoDB]
    L --> SUP{Supervisor LLM<br/>IntentResult}
    SUP -->|ProductEvent| P[Product node<br/>LLM entity -> MongoDB -> LLM answer + source_url]
    SUP -->|CompanyEvent| R[RAG node<br/>query rewrite -> top-3 -> grounded answer]
    SUP -->|RechargeEvent| RC[Recharge node<br/>extract -> slot fill -> approval -> perform_recharge]
    SUP -->|HistoryEvent| H[History node<br/>last 5, newest first]
    SUP -->|SupportEvent| SP[Support node<br/>mock ticket]
    SUP -->|GeneralEvent| G[General chat]
    SUP -->|TroubleshootEvent| T[Troubleshooting bonus<br/>DishTV FAQ, repeats -> support]
    P & R & RC & H & SP & G & T --> PE[persist: state checkpoint + chat log]
    PE --> E[StopEvent]
```
Troubleshooting and DishTV-FAQ help are **internal sub-routes of `general_chat`** (decided by the `topic` field), so the six assignment intents are unchanged.

## Ingestion pipeline
JSON/PDF load -> extract -> Pydantic validation -> clean + dedupe -> LlamaIndex `Document`s -> `SentenceSplitter` (384/64 BGE tokenizer tokens) -> local BGE embeddings (384 dims) -> persisted index per knowledge base -> manifest (provider, model, dimensions, chunking, fingerprint) -> retrieval check.
Unchanged sources are skipped; an index built with another embedding model is **rejected**, and is **backed up to `storage/backup/`** before being replaced.
Ingestion is local and does not need any API key or send text to Claude. Initial model download may require internet; cached weights are reused. Old manifests missing embedding settings are rebuilt once.

## Setup (PowerShell)
**Migration note:** This archive includes the original `uv.lock` as a dependency resolution starting point, not a verified Claude lock. Regenerate it before running. `requirements.txt` lists direct dependencies until you export the newly resolved lock. Python 3.11 is required. Use a fresh folder rather than overwriting your original project.

```powershell
uv lock
uv sync
uv export --format requirements-txt --no-dev --no-hashes -o requirements.txt
Copy-Item .env.example .env  # ONLY in a fresh folder without .env; edit locally
```
In `.env`, enter `ANTHROPIC_API_KEY` (never share it). Leave `ANTHROPIC_DATA_APPROVED=false` until your organisation approves sending conversation context and retrieved knowledge to Anthropic, then set it true. If old terminal variables override `.env`, remove `LLM_PROVIDER`, `LLM_MODEL`, `EMBEDDING_PROVIDER`, `EMBEDDING_MODEL`, and `EMBEDDING_DIMENSIONS` from that terminal session or open a fresh one. Do not print key values. Start MongoDB before seeding.

Run each command separately and check the result:
```powershell
uv run python -m model_provider --local        # real BGE dimension check, no Claude API call
uv run python -m ingestion.pipeline            # local indexes; reuse only if manifest matches
uv run python -m ingestion.retrieval_check     # real local retrieval; no Claude key needed
uv run python -m ingestion.seed_data           # MongoDB: 3 products + dummy recharges (idempotent)
uv run pytest -v                               # mocked tests, no paid requests
uv run python -m model_provider --check        # Claude model listing, tiny synthetic call and local BGE check
```
`--rebuild` forces index regeneration, free of API charges. Once weights are cached, optionally set `EMBEDDING_LOCAL_ONLY=true`. For the most reproducible embeddings, configure `EMBEDDING_REVISION` to a known immutable Hugging Face model commit (default `main` is a moving ref); changing it requires a rebuild.

Phoenix (terminal 1), then DishBot (terminal 2):
```powershell
uvx --from arize-phoenix phoenix serve          # http://localhost:6006
uv run python main.py                          # http://127.0.0.1:8000/docs
```
If Phoenix was not running at startup, restart DishBot after starting Phoenix. `/health` reports configuration and index readiness, not a real paid model call.

Opt-in real tests:
```powershell
$env:RUN_LOCAL_MODEL_TESTS="1"
uv run pytest tests/test_local_model.py -v      # local BGE/retrieval, free
Remove-Item Env:RUN_LOCAL_MODEL_TESTS
$env:RUN_ANTHROPIC_TESTS="1"
uv run pytest tests/test_real_anthropic.py -v   # synthetic prompts; costs credits
Remove-Item Env:RUN_ANTHROPIC_TESTS
```
MongoDB collections: `products_collection`, `recharge_history_collection`, `chats_collection` (turn documents `kind="turn"` + one state checkpoint per conversation `kind="state"`, every query filtered by `user_id`).

## How each part works
- **State (Pydantic V2)**: `ConversationState` (conversation_id, user_id, latest_message, bounded history, current_intent, last_product, active_task, pending_recharge_details, awaiting_confirmation, issue_counter, sentiment, sources, ticket_id) lives in the workflow `Context` and is checkpointed to MongoDB each turn, so it survives restarts.
- **Supervisor**: structured `IntentResult` from the LLM. Code adds safety rules only: bare Yes/No while an approval is pending, negative sentiment -> support, invalid output -> safe fallback.
- **Product**: LLM extracts the product (aliases, pronouns via `last_product`) -> MongoDB -> LLM answers from the description only -> `source_url` comes from the database.
- **RAG**: history-aware query rewrite -> top 3 chunks -> numbered context -> LLM returns the references it used -> the `source` merges every used page/URL (e.g. `file.pdf (pages 2-3, 18)`).
- **Recharge**: LLM only extracts amount/package. `user_id` always from the request. Approval = exact Yes from a fixed word list, checked by code, against the state saved in MongoDB. `perform_recharge` (LlamaIndex `FunctionTool`) refuses unless `user_confirmed is True`, and its transaction id `MOCK-<operation_id>` is upserted, so repeats never duplicate.
- **History**: DB query only (no LLM), newest 5, current user.
- **Support**: human request / clearly negative sentiment / same issue repeated `ISSUE_REPEAT_THRESHOLD` times (default 2). Reply: "I am connecting you with a live agent. Your ticket ID is #TKT-...", plus a note that it is simulated.
- **Observability**: with `PHOENIX_ENABLED=true`, OpenInference traces every LLM/embedding/retrieval call; a `supervisor.route` span carries the chosen intent.

## Swagger demo (POST /chat, same `user_id` + `conversation_id` per flow)
1. "What features does Dish SMRT Hub have?" -> product + source URL
2. "Tell me about Dish HD." then "How much does it cost?" -> memory; says price is not in the record
3. "What services does TechChefz Digital offer?" then "And where are they located?"
4. "I want to recharge my account." -> "500 rupees." -> "Hindi package." -> approval question -> "Yes" (use `user_001`)
5. "Recharge my Hindi package for 300 rupees." -> "No"
6. "Show my last five recharge transactions."
7. "I want to speak to a human agent."
8. "My DishTV signal is not working." twice (new conversation) -> escalation
9. "Hello."
10. Open Phoenix and screenshot a trace showing `supervisor.route` followed by the worker.

## Known limitations and verification status
- This migration was made from the uploaded pre-migration source, not the live Windows workspace. Static checks and standalone Pydantic/data checks passed; full Pytest, real model downloads, MongoDB and Phoenix were not run in the editing environment because package downloads timed out and the user's API key/local services were not available.
- The previous **120 passed / 3 skipped** report is for the old version, not this migration. Run the updated suite locally before claiming completion.
- The original lock must be resolved against the revised `pyproject.toml`. No newer locked versions are invented. The new `requirements.txt` is a direct dependency list; export after `uv lock`/`uv sync`.
- No real Claude credentials, model weights or vector index were included. `ANTHROPIC_DATA_APPROVED` defaults to false. Model access is verified by `--check`, not assumed from the model name.
- The chatbot does not have production authentication; supplied IDs are for a local assignment demo only. Recharges and tickets are simulated.
- Product prices are not in the records. Dish Hybrid uses the supplied 2019 press-release description; confirm current availability and terms with DishTV. No new website scraping was performed during migration.
- Real Phoenix routing screenshot is still required; capture from a successful live `/chat` trace.

## Security
Keys only in local `.env` (`SecretStr`; redacted errors); do not include `.env` in shared archives or Git. Local ingestion and retrieval do not call paid providers. Claude receives conversation context and retrieved passages during `/chat`; organisational approval is required. Use dummy customer data. Do not publish supplied company documents or traces without authorisation.

## Models, prices and cost control
| Model | Use | Input / 1M | Output / 1M |
|---|---|---:|---:|
| `claude-haiku-5-5` | Supervisor, extraction and generation | $0.10 | $0.50 |
| `BAAI/bge-small-en-v1.5` (384 dims) | Document and query embeddings on CPU | $0 API charge | N/A |

Standard short-context Haiku 5.5 pricing, verified 16 Dec 2026: [Anthropic pricing](https://platform.claude.com/docs/en/about-claude/pricing). Cache reads $0.01/1M, 5-minute writes $0.125/1M, 1-hour writes $0.20/1M. Update all price settings if changing model. These estimates assume short-context rates and exclude tax. No automatic costly model fallback.
- Structured extraction uses a forced, schema-only Claude tool call through LlamaIndex chat (Pydantic validates the arguments). The output limit is 300 tokens by default; no custom sampling controls are sent for Haiku 5.5. Recharge execution is separate and local, after the human approval gate.
- Bounded history and top-3 retrieval. Embeddings are persisted and not rebuilt on server startup.
- Actual reported input/output/cache tokens are used for cost estimates. Anthropic input tokens exclude cache reads/writes; local embedding word counts are approximate, and their API cost is zero. Cost tracking is not a billing statement.
- `LIVE_TEST_BUDGET_USD=0.10` is a **warning threshold**, not a hard account cap. Run only the explicit small live tests after approval; enforce actual spending limits in the provider account.
- Permanent API authentication, permission, model and billing errors stop immediately; temporary errors have bounded retries.

## Assignment audit (code inspection, not live verification)
| Requirement | Implementation | Status |
|---|---|---|
| Six intents and event-driven Supervisor | `workflow.py`, `nodes/supervisor.py` | Retained; rerun tests and verify Claude |
| Product DB and source URLs | `nodes/products.py`, `data/products.json`, `ingestion/seed_data.py` | Three source records present; DB/live verification pending |
| TechChefz text ingestion, transformation, top 3 | `ingestion/`, `nodes/rag.py`, `retrieval.py` | Local BGE migration made; real index build pending |
| Pydantic state and extraction, HITL | `models.py`, `nodes/recharge.py` | Retained; tool-call migration and exact Yes gate require runtime tests |
| Last 5 transactions | `nodes/history.py`, `database.py` | Retained; rerun tests |
| Escalation, repeated issues, bonus troubleshooting | `nodes/support.py`, `nodes/troubleshoot.py` | Retained; rerun tests |
| Chats and checkpoints | `database.py`, `workflow.py` | Retained; test with local MongoDB |
| FastAPI contract, minimal endpoints | `app.py`, `main.py`, `models.py` | Retained; runtime pending |
| Observability, screenshot | `tracing.py`, `usage.py` | Adapted; actual trace screenshot pending |
| README, architecture, requirements | This file, `requirements.txt` | Included; lock/export pending |

## Push to GitHub (only after approval and company authorisation)
```powershell
git init; git add .; git status      # confirm .env and storage/ are NOT listed
git commit -m "DishBot assignment"
git remote add origin <your-repo-url>; git push -u origin main
```
Keep the BGE cache. Do not delete the original project or existing MongoDB records.
