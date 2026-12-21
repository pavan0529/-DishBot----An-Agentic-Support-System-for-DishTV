# DishBot — An Agentic Support System for DishTV

**An intent-driven conversational support backend built with LlamaIndex, Retrieval-Augmented Generation (RAG), Anthropic Claude, and FastAPI.**

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![LlamaIndex](https://img.shields.io/badge/Orchestration-LlamaIndex-6B46C1)](https://www.llamaindex.ai/)
[![MongoDB](https://img.shields.io/badge/Database-MongoDB-47A248?logo=mongodb&logoColor=white)](https://www.mongodb.com/)
[![Arize Phoenix](https://img.shields.io/badge/Observability-Arize%20Phoenix-EA580C)](https://phoenix.arize.com/)

DishBot is a supervisor–worker AI assistant developed as part of a GenAI engineering training assignment. It classifies customer messages, routes them to specialised workers, retrieves relevant information from local knowledge bases and MongoDB, and maintains conversation state across requests.

> **Demo scope:** This is a standalone backend, not an integration with the live DishTV website. Recharge transactions and support tickets are simulated; no real payments or live agent connections occur.

## Table of contents

- [Key features](#key-features)
- [Technology stack](#technology-stack)
- [Architecture](#architecture)
- [Workflow and intent routing](#workflow-and-intent-routing)
- [Ingestion and RAG pipeline](#ingestion-and-rag-pipeline)
- [Project structure](#project-structure)
- [Getting started](#getting-started)
- [API reference](#api-reference)
- [Chatbot demonstration](#chatbot-demonstration)
- [Database design](#database-design)
- [Observability](#observability)
- [Testing and validation](#testing-and-validation)
- [Security and limitations](#security-and-limitations)

## Key features

- **Intelligent routing:** A Claude-powered supervisor classifies messages into six supported intents and dispatches them through event-driven LlamaIndex workflows.
- **Grounded answers:** Product information comes from MongoDB, while company information and DishTV FAQs are retrieved from indexed knowledge bases with source references.
- **Local embeddings:** BGE-small generates 384-dimensional document and query embeddings locally on CPU, with no paid embedding API.
- **Multi-turn conversations:** History-aware query rewriting, follow-up questions and persistent conversation checkpoints support contextual interactions.
- **Human-in-the-loop recharge:** Structured extraction, validation and explicit user confirmation are required before executing a mock recharge tool.
- **Support escalation:** Direct human-agent requests, negative sentiment and repeated unresolved technical issues can trigger simulated support tickets.
- **Observability:** Phoenix/OpenInference traces record routing and model activity; token usage and estimated LLM costs are tracked.
- **Minimal REST API:** Three application endpoints with Pydantic validation and interactive Swagger documentation.

## Technology stack

| Layer | Technology | Purpose |
|---|---|---|
| Language | Python 3.11 | Application logic |
| Agent orchestration | LlamaIndex Workflows | Start, routing, worker and stop events |
| LLM | Anthropic Claude Haiku (`claude-haiku-5-5`, configurable) | Intent classification, structured extraction and generation |
| Embeddings | Hugging Face `BAAI/bge-small-en-v1.5` | Local semantic embeddings (384 dimensions) |
| Vector storage | LlamaIndex persisted vector indexes | Similarity search and retrieval |
| Database | MongoDB / PyMongo | Products, recharge history and conversation state |
| API | FastAPI / Uvicorn | HTTP endpoints and Swagger UI |
| Validation | Pydantic v2 | API schemas, state and structured outputs |
| Observability | Arize Phoenix / OpenInference | Tracing and routing inspection |
| Dependency management | uv | Environment and dependency resolution |
| Testing | pytest, pytest-asyncio, mongomock | Unit, integration and offline tests |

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

## Workflow and intent routing

Every `POST /chat` request starts a workflow. The application loads the saved conversation state, classifies the current message, runs the selected worker, persists the updated state and returns the final response.

| Intent | Worker | Behaviour |
|---|---|---|
| `general_chat` | General | Greetings, conversational responses and internal FAQ/troubleshooting routing |
| `product_inquiry` | Products | Extract product name, query MongoDB and generate a grounded answer with its source URL |
| `company_info` | RAG | Rewrite queries using conversation history, retrieve relevant passages and cite sources |
| `recharge_request` | Recharge | Extract amount/package, fill missing fields, ask for confirmation and execute a mock transaction only on approval |
| `history_check` | History | Return up to five most recent recharge transactions for the request's user |
| `escalate_support` | Support | Generate a simulated ticket and explicitly identify the handoff as a demo |

The supervisor uses a Pydantic-validated `IntentResult`. Application rules enforce confirmation handling and safe fallbacks. Technical troubleshooting remains a sub-route rather than a seventh assignment intent.

### Human-in-the-loop recharge

```mermaid
flowchart TD
    A[Recharge request] --> B[Extract amount and package]
    B --> C{All details present?}
    C -->|No| D[Ask for missing details]
    D --> B
    C -->|Yes| E[Save pending recharge and request approval]
    E --> F{Explicit confirmation?}
    F -->|Yes| G[Re-read saved state and validate approval]
    G --> H[Execute mock recharge tool]
    H --> I[Save transaction and clear pending state]
    F -->|No| J[Cancel and clear pending state]
    F -->|Unclear or revised details| B
```

The LLM extracts details but cannot authorise a transaction. Approval is validated in application code against state stored in MongoDB. Each operation uses an idempotent mock transaction ID to prevent duplicate records when retried.

## Ingestion and RAG pipeline

DishBot maintains separate indexes for the DishTV and TechChefz knowledge bases.

```mermaid
flowchart LR
    A[JSON and PDF sources] --> B[Load and validate]
    B --> C[Clean and deduplicate]
    C --> D[Create documents]
    D --> E[Chunk text]
    E --> F[Local BGE embeddings]
    F --> G[Persist indexes and manifests]
    G --> H[Retrieve and rerank]
    H --> I[Top 3 passages]
```

| Configuration | Default |
|---|---|
| Chunk size | 384 tokenizer tokens |
| Chunk overlap | 64 tokens |
| Embedding dimensions | 384 |
| Retrieval top K | 3 |
| Index directory | `storage/` |
| Embedding device | CPU |

The pipeline loads supplied JSON and PDF data, validates records, retains source metadata and builds persistent LlamaIndex indexes. A manifest records embedding configuration, chunking and source fingerprints to detect incompatible or outdated indexes.

The retrieval layer combines semantic similarity with priority for exact DishTV error codes and specific TechChefz section-title matches. It returns the best three chunks with source metadata and original similarity scores. For company responses, history-aware query rewriting precedes retrieval; Claude generates answers using the retrieved context and declares the references used.

Unchanged compatible indexes can be reused. Changing the embedding configuration requires rebuilding the indexes. Ingestion and direct retrieval do not invoke Claude or require a paid embedding service. The initial local model download requires network access.

## Project structure

```text
dishbot_claude/
├── main.py                    # Application entry point
├── app.py                     # FastAPI routes and error handling
├── config.py                  # Environment-based configuration
├── model_provider.py          # Claude and embedding model setup
├── models.py                  # Pydantic schemas and conversation state
├── workflow.py                # LlamaIndex events and orchestration
├── database.py                # MongoDB repository
├── retrieval.py               # Semantic search and reranking
├── tracing.py                 # Phoenix/OpenInference instrumentation
├── usage.py                   # Token usage and estimated costs
├── nodes/
│   ├── supervisor.py          # Intent classification
│   ├── products.py            # Product lookups
│   ├── rag.py                 # Knowledge-base answers
│   ├── recharge.py            # Confirmation and mock recharge tool
│   ├── history.py             # Recharge history
│   ├── support.py             # Mock support escalation
│   ├── general.py             # General chat
│   ├── troubleshoot.py        # DishTV troubleshooting
│   └── common.py              # Shared worker utilities
├── ingestion/
│   ├── loaders.py             # JSON/PDF parsing and validation
│   ├── pipeline.py            # Cleaning, chunking and indexing
│   ├── vector_store.py        # Index persistence and manifests
│   ├── seed_data.py           # MongoDB sample data
│   └── retrieval_check.py     # Retrieval smoke tests
├── data/                      # Authorised knowledge and sample product data
├── tests/                     # Automated and opt-in integration tests
├── storage/                   # Generated indexes (local; ignored by Git)
├── .env.example               # Configuration template
├── .gitignore
├── pyproject.toml
├── uv.lock
├── requirements.txt
└── README.md
```

## Getting started

### Prerequisites

- Python 3.11 and [uv](https://docs.astral.sh/uv/)
- MongoDB Community Server running locally (MongoDB Compass is optional)
- A valid Anthropic API key with access to the configured Claude model
- Organisation approval for processing retrieved knowledge and conversation context through Anthropic
- Authorised copies of the required knowledge-base files under `data/`

The commands below use Windows PowerShell. Run them from the project root.

### 1. Install the dependencies

```powershell
uv sync
```

If using the original migration archive or if its lock is out of date, regenerate the lock and exported requirements:

```powershell
uv lock
uv sync
uv export --format requirements-txt --no-dev --no-hashes -o requirements.txt
```

### 2. Configure the environment

For a fresh checkout only, create a local configuration file:

```powershell
Copy-Item .env.example .env
```

Do not overwrite an existing working `.env`. Edit the file locally and set the values required by your environment.

| Variable | Purpose / example |
|---|---|
| `ANTHROPIC_API_KEY` | Your Anthropic API key; never commit this value |
| `LLM_PROVIDER` | `anthropic` |
| `LLM_MODEL` | `claude-haiku-5-5` |
| `EMBEDDING_PROVIDER` | `huggingface` |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` |
| `EMBEDDING_DIMENSIONS` | `384` |
| `EMBEDDING_DEVICE` | `cpu` |
| `ANTHROPIC_DATA_APPROVED` | `false` by default; set to `true` only after approval |
| `MONGODB_URI` | `mongodb://localhost:27017` |
| `MONGODB_DATABASE` | `dishbot` |
| `VECTOR_STORE_PATH` | `storage` |
| `PHOENIX_ENABLED` | `true` |
| `PHOENIX_COLLECTOR_ENDPOINT` | `http://localhost:6006` |

See `.env.example` for all supported settings. Model availability depends on the API key and provider account; verify it with the provider check.

### 3. Build and verify the knowledge bases

```powershell
uv run python -m model_provider --local
uv run python -m ingestion.pipeline
uv run python -m ingestion.retrieval_check
```

To force a rebuild when changing embedding settings:

```powershell
uv run python -m ingestion.pipeline --rebuild
```

### 4. Seed MongoDB

Start MongoDB before running:

```powershell
uv run python -m ingestion.seed_data
```

Seeding upserts the three supplied product records and six dummy recharge transactions. Existing records are not deleted.

### 5. Check Claude and the embedding model

After obtaining approval and API access:

```powershell
uv run python -m model_provider --check
```

This performs a small paid Claude generation check and local embedding validation. Embedding generation has no API charge.

### 6. Start the services

**Terminal 1 — Phoenix**

```powershell
uvx --from arize-phoenix phoenix serve
```

**Terminal 2 — DishBot**

```powershell
uv run python main.py
```

| Interface | URL |
|---|---|
| Swagger UI | [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) |
| API health | [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health) |
| Phoenix dashboard | [http://localhost:6006](http://localhost:6006) |

Start Phoenix before DishBot; if tracing was unavailable at startup, restart DishBot after Phoenix is running.

## API reference

The application exposes exactly three business endpoints. FastAPI also provides its built-in documentation routes.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | MongoDB connectivity, index readiness, model configuration and tracing status |
| POST | `/rag/retrieve` | Direct local retrieval without LLM answer generation |
| POST | `/chat` | Run the supervisor–worker conversation workflow |

### POST /chat

Example request:

```json
{
  "message": "Tell me about Dish SMRT Hub.",
  "user_id": "user_001",
  "conversation_id": "product-demo-001"
}
```

Illustrative response shape:

```json
{
  "response": "A grounded answer based on the stored product description.",
  "source": "https://www.dishtv.in/",
  "status": "success"
}
```

The actual answer and source depend on the selected worker and retrieved records. Sources may contain URLs, document/page references, or be `null` when no external reference is applicable. Use the same `user_id` and `conversation_id` for related follow-up messages.

### POST /rag/retrieve

```json
{
  "query": "Does TechChefz provide AI and automation services?",
  "knowledge_base": "techchefz"
}
```

Use `dishtv` or `techchefz` to search a specific index; omit `knowledge_base` or set it to `null` to search both. The response includes the query, status and ranked chunks containing text, similarity scores, source references and metadata.

### Error handling

Invalid API inputs use FastAPI/Pydantic validation. The application maps missing configuration, database or index unavailability, provider failures, rate limits and timeouts to appropriate HTTP error responses without exposing secrets or raw stack traces. The health endpoint checks configuration and readiness, not live Claude connectivity.

## Chatbot demonstration

Open Swagger UI, expand `POST /chat`, select **Try it out**, enter the request JSON and execute.

| Scenario | Example message | Demonstrates |
|---|---|---|
| General chat | Hello, how are you? | General worker |
| Product inquiry | Tell me about Dish SMRT Hub. | MongoDB product lookup and source |
| Company information | What services does TechChefz offer? | Grounded RAG generation |
| Conversation context | Where is the company headquartered? | History-aware follow-up in the same conversation |
| Recharge | I want to recharge my account. | Slot filling and approval |
| Transaction history | Show my last five recharges. | User-specific history |
| Support escalation | I want to talk to a human. | Simulated support ticket |
| Technical issue | What is DishTV error 301? | FAQ/technical error retrieval |

For the seeded history scenario use `user_001`. Use new conversation IDs for independent scenarios.

### Example recharge conversation

Illustrative multi-turn interaction; exact bot wording may vary.

| Participant | Message |
|---|---|
| User | I want to recharge my account. |
| DishBot | Please provide the amount and package name. |
| User | ₹500 for the Hindi package. |
| DishBot | You are about to recharge for ₹500 on the Hindi package. Do you approve? (Yes/No) |
| User | Yes |
| DishBot | Mock recharge successful; a simulated transaction ID is returned. |

Test cancellation in a separate conversation by replying `No` instead. Verify no new transaction is created by the cancelled request. The package is illustrative; no actual payment is processed.

## Database design

The default MongoDB database is `dishbot`.

| Collection | Contents |
|---|---|
| `products_collection` | Product name, description and source URL for Dish HD, Dish SMRT Hub and Dish Hybrid |
| `recharge_history_collection` | User ID, transaction ID, amount, package, date, status and demo flags |
| `chats_collection` | Conversation turn documents (`kind="turn"`) and workflow state checkpoints (`kind="state"`) |

Conversation state is keyed by user and conversation IDs and includes bounded history, current intent, last product, pending recharge details, confirmation status and issue counters. The workflow checkpoints state after every turn so it can be restored on subsequent requests.

MongoDB stores structured records and conversation history. Document embeddings and vector indexes are persisted separately in LlamaIndex local storage.

## Observability

Arize Phoenix, together with OpenInference instrumentation, makes workflow execution inspectable through traces. The custom `supervisor.route` span exposes the chosen intent, and LlamaIndex instrumentation records model, embedding and retrieval operations. Application usage tracking estimates generation cost from reported token counts.

To inspect a trace:

1. Start Phoenix and DishBot.
2. Send a product inquiry or a company information request through Swagger.
3. Open the Phoenix dashboard and select the DishBot trace project.
4. Inspect the supervisor routing span, worker activity and available model/retrieval spans.
5. Capture an authorised screenshot showing the selected route and worker execution for the assignment demonstration.

Do not publish unredacted traces: they may contain user messages or retrieved knowledge. Cost estimates are not billing statements. The embedding API cost is zero; Claude usage is billed by the provider. Adjust configured pricing if changing models or provider rates, and enforce spending limits at the provider account level.

## Testing and validation

Run the default offline suite:

```powershell
uv run python -m pytest -v
```

The offline suite covers request validation, supervisor routing, recharge confirmation and cancellation, memory, database operations, retrieval, provider error mapping and observability behaviour using test doubles. Real model tests are opt-in.

| Validation | Reported local result |
|---|---|
| Automated suite after retrieval patch | 128 passed, 5 skipped |
| Local knowledge-base retrieval check | 5/5 passed |
| Swagger chat demonstration | All six intent routes tested successfully |
| Live support escalation | HTTP 200, simulated ticket returned |

These are results reported from the development machine, not CI badges or guarantees for another environment. Re-run tests after changing dependencies or configuration. The five skipped tests require explicit opt-in for local model or real Anthropic integration testing.

**Optional local model test (no paid API):**

```powershell
$env:RUN_LOCAL_MODEL_TESTS="1"
uv run python -m pytest tests/test_local_model.py -v
Remove-Item Env:RUN_LOCAL_MODEL_TESTS
```

**Optional Claude integration tests (paid API):**

```powershell
$env:RUN_ANTHROPIC_TESTS="1"
uv run python -m pytest tests/test_real_anthropic.py -v
Remove-Item Env:RUN_ANTHROPIC_TESTS
```

Run live tests only with approved data, appropriate API access and sufficient credits. Confirm cancellation, state restoration after restart and actual Phoenix routing traces during final acceptance testing.

## Security and limitations

- Keep `.env`, credentials, local model weights, generated indexes, database dumps and raw trace exports out of Git.
- The API is intended for local use on `127.0.0.1`. It has no production authentication; request-supplied user IDs must not be treated as authenticated identities.
- Use dummy customer identifiers and simulated transactions. The system cannot process real payments or connect to a live DishTV support representative.
- Claude receives conversation context and retrieved passages during chat; organisational authorisation is required before enabling this.
- Product knowledge is limited to the supplied records. Prices, package availability and current service terms must be verified with DishTV.
- Share company documents and screenshots only with authorised reviewers. Missing restricted source data must be supplied separately before rebuilding its indexes.
- The project is a training/demo implementation, not a production service or an official DishTV application.

## Project scope

Developed for a GenAI engineering assignment using LlamaIndex instead of LangGraph, a compact `main.py` entry point, uv dependency management, local open-source embeddings and three focused API endpoints.

**Author:** Pavan Sai Teja

**Context:** GenAI engineering training assignment at TechChefz Digital.
