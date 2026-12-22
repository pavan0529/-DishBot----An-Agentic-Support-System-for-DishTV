# DishBot — An Agentic Support System for DishTV

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![LlamaIndex](https://img.shields.io/badge/LlamaIndex-Workflows-475569)
![MongoDB](https://img.shields.io/badge/MongoDB-47A248?logo=mongodb&logoColor=white)
![Tests](https://img.shields.io/badge/Tests-134%20passed-brightgreen)

DishBot is a GenAI-powered customer support backend designed to handle DishTV-related queries, product enquiries, recharge requests, transaction history and support escalation through a single conversational API. It also answers questions about TechChefz Digital using a dedicated knowledge base.

The application combines LlamaIndex Workflows, Claude, retrieval-augmented generation (RAG), locally generated embeddings and MongoDB to provide context-aware support. It uses Arize Phoenix for observability and exposes a minimal set of FastAPI endpoints.

> **Project scope:** DishBot is a training and demonstration project. Recharge transactions and human-agent escalation are simulated; it does not process real payments or connect to DishTV's live support systems.

## Table of contents

- [Features](#features)
- [Technology stack](#technology-stack)
- [Project structure](#project-structure)
- [Getting started](#getting-started)
- [API reference](#api-reference)
- [Chatbot demonstration](#chatbot-demonstration)
- [Knowledge bases and data storage](#knowledge-bases-and-data-storage)
- [Observability](#observability)
- [Testing](#testing)
- [Security and limitations](#security-and-limitations)

## Features

| Feature | Description |
| --- | --- |
| General conversation | Handles greetings and general customer interactions. |
| Product enquiries | Retrieves product descriptions and source references from MongoDB. |
| Company information | Answers TechChefz questions using retrieved knowledge-base content. |
| DishTV assistance | Retrieves FAQs, technical error information and troubleshooting guidance. |
| Recharge requests | Collects the amount and package, requests explicit confirmation and records a simulated recharge. |
| Recharge history | Retrieves the user's most recent recharge transactions. |
| Support escalation | Generates a simulated support ticket on request or when escalation conditions are met. |
| Conversation memory | Maintains context and pending actions across requests using the same user ID. |
| Observability | Records routing, retrieval and model activity through Arize Phoenix. |

## Technology stack

| Technology | Purpose |
| --- | --- |
| Python 3.11 | Application development |
| FastAPI / Uvicorn | REST API and local server |
| LlamaIndex Workflows | Event-driven orchestration and intent routing |
| Anthropic Claude | Intent classification, information extraction and response generation |
| Hugging Face — `BAAI/bge-small-en-v1.5` | Local, open-source text embeddings (384 dimensions) |
| LlamaIndex vector storage | Persistent knowledge-base indexes and similarity search |
| MongoDB / PyMongo | Product data, conversation state and recharge history |
| Pydantic | Request, response and data validation |
| PyPDF | PDF document processing |
| Arize Phoenix / OpenInference | Tracing and observability |
| pytest | Automated testing |
| uv | Dependency management and virtual environments |

## Project structure

```text
dishbot/
├── main.py                       # Application entry point
├── app/
│   ├── main.py                   # FastAPI application instance
│   ├── api/
│   │   └── v1/
│   │       └── routes.py         # API endpoints
│   ├── core/
│   │   ├── config.py             # Environment and application settings
│   │   ├── model_provider.py     # Claude and embedding configuration
│   │   ├── tracing.py            # Phoenix integration
│   │   └── usage.py              # Token usage and estimated cost
│   ├── agents/
│   │   ├── nodes.py              # Consolidated routing and handler logic
│   │   ├── workflow.py           # LlamaIndex event-driven workflow
│   │   └── retrieval.py          # Knowledge-base retrieval and ranking
│   ├── schemas/
│   │   └── models.py             # Pydantic schemas
│   ├── database/
│   │   └── connection.py         # MongoDB access and persistence
│   └── ingestion/
│       ├── loaders.py            # Source document loading
│       ├── pipeline.py           # Ingestion and embedding generation
│       ├── vector_store.py       # Index persistence and compatibility
│       ├── seed_data.py          # Initial database records
│       └── retrieval_check.py    # Retrieval smoke tests
├── data/                        # Authorised source and processed data
├── storage/                     # Generated local vector indexes
├── tests/                       # Automated test suite
├── .env.example                 # Environment configuration template
├── .gitignore
├── .python-version
├── pyproject.toml
├── uv.lock
├── requirements.txt
└── README.md
```

Package initialisation files are omitted from the tree for readability. The local `.env`, generated indexes and virtual environment are not intended for version control.

## Getting started

### Prerequisites

- Python 3.11
- [uv](https://docs.astral.sh/uv/getting-started/installation/)
- [MongoDB Community Server](https://www.mongodb.com/try/download/community)
- A valid Anthropic API key with access to the configured Claude model
- Authorised access to the source knowledge-base documents

The following commands use Windows PowerShell. Run them from the directory containing the root `main.py`.

### 1. Clone and install

```powershell
git clone https://github.com/pavan0529/-DishBot----An-Agentic-Support-System-for-DishTV.git dishbot
cd dishbot
uv sync
```

### 2. Configure environment variables

For a new checkout only:

```powershell
Copy-Item .env.example .env
```

Edit `.env` locally and supply your Anthropic API key. Do not overwrite an existing working configuration.

| Variable | Default or required value |
| --- | --- |
| `ANTHROPIC_API_KEY` | Your private Anthropic API key |
| `LLM_PROVIDER` | `anthropic` |
| `LLM_MODEL` | `claude-haiku-5-5` |
| `MAX_OUTPUT_TOKENS` | `300` |
| `EMBEDDING_PROVIDER` | `huggingface` |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` |
| `EMBEDDING_DIMENSIONS` | `384` |
| `EMBEDDING_DEVICE` | `cpu` |
| `ANTHROPIC_DATA_APPROVED` | `false` (enable only with organisational permission) |
| `MONGODB_URI` | `mongodb://localhost:27017` |
| `MONGODB_DATABASE` | `dishbot` |
| `VECTOR_STORE_PATH` | `storage` |
| `PHOENIX_ENABLED` | `true` |
| `PHOENIX_COLLECTOR_ENDPOINT` | `http://localhost:6006` |

See `.env.example` for the complete configuration. Set `ANTHROPIC_DATA_APPROVED=true` only after obtaining permission to send conversation context and retrieved passages to Anthropic. Model availability and API credits depend on the provider account.

### 3. Prepare the knowledge bases

```powershell
uv run python -m app.core.model_provider --local
uv run python -m app.ingestion.pipeline
uv run python -m app.ingestion.retrieval_check
```

The first execution may download the embedding model from Hugging Face. Embeddings are generated locally without paid embedding API calls. To rebuild the indexes when required:

```powershell
uv run python -m app.ingestion.pipeline --rebuild
```

### 4. Initialise MongoDB

Ensure MongoDB is running, then execute:

```powershell
uv run python -m app.ingestion.seed_data
```

This seeds the supplied product records and six dummy recharge transactions for `user_001`. Repeated seeding does not duplicate these records or delete existing transactions.

### 5. Validate model access

After confirming data-processing approval and API access:

```powershell
uv run python -m app.core.model_provider --check
```

This performs a local embedding check and a small paid Claude generation request.

### 6. Start the application

**Terminal 1 — Arize Phoenix**

```powershell
uvx --from arize-phoenix phoenix serve
```

**Terminal 2 — FastAPI**

```powershell
uv run python main.py
```

| Service | Local URL |
| --- | --- |
| Swagger UI | [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) |
| Health check | [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health) |
| Phoenix dashboard | [http://localhost:6006](http://localhost:6006) |

Start Phoenix before FastAPI to enable tracing on application startup.

## API reference

DishBot provides three application endpoints:

| Method | Endpoint | Description |
| --- | --- | --- |
| GET | `/health` | Checks database connectivity, index readiness and model configuration. |
| POST | `/chat` | Processes a customer message and returns a conversational response. |
| POST | `/rag/retrieve` | Retrieves relevant knowledge-base chunks without generating an LLM answer. |

### POST /chat

**Request body**

```json
{
  "message": "Tell me about Dish SMRT Hub.",
  "user_id": "user_001"
}
```

**Illustrative response**

```json
{
  "response": "A product description based on the stored knowledge.",
  "source": "https://www.dishtv.in/",
  "status": "success"
}
```

The actual answer and source depend on the selected route and available data. The source may be a URL, a document reference or `null`.

Only `message` and `user_id` are required. Conversation identity is managed internally by the server; clients do not need to provide a conversation ID. Keep the same user ID for related follow-up messages and multi-turn recharge requests.

### POST /rag/retrieve

```json
{
  "query": "What services does TechChefz offer?",
  "knowledge_base": "techchefz"
}
```

The endpoint returns ranked chunks, their text, similarity scores, source references and metadata. Choose `dishtv` or `techchefz` as the knowledge base, or omit the field to search both.

### GET /health

Returns the application's readiness information, including MongoDB connectivity, vector index compatibility, key configuration and Phoenix tracing status. It does not make a live Claude generation request.

Invalid inputs, missing indexes, database errors and provider failures are handled through appropriate HTTP responses.

## Chatbot demonstration

Open Swagger UI, expand `POST /chat`, select **Try it out**, enter the request body and click **Execute**.

| Scenario | Example message |
| --- | --- |
| General conversation | Hello, how are you? |
| Product enquiry | Tell me about Dish SMRT Hub. |
| Company information | What services does TechChefz offer? |
| Recharge request | I want to recharge my DishTV account. |
| Recharge history | Show my last five recharges. |
| Troubleshooting | What is DishTV error 301? |
| Support escalation | I want to talk to a human. |

Use `user_001` for the seeded recharge history. Use a separate demo user ID for an independent conversation.

### Multi-turn recharge example

Send the following messages one at a time using the same user ID:

1. `I want to recharge my DishTV account.`
2. `₹500 for Dummy Pack A.`
3. Review the bot's confirmation prompt.
4. Respond with `Yes` to approve the simulated recharge, or `No` to cancel.

On approval the system records a mock transaction. No real payment is made; cancellation must not create a transaction.

## Knowledge bases and data storage

### Knowledge bases

- **DishTV:** Extracted website FAQs, product and technical support information.
- **TechChefz:** Supplied company documentation and extracted text.

The ingestion process validates records, removes duplicates, creates text chunks, generates local embeddings and persists separate LlamaIndex indexes. Retrieved content is used to ground chatbot answers with source references.

| Retrieval setting | Value |
| --- | --- |
| Embedding dimensions | 384 |
| Chunk size | 384 tokens |
| Chunk overlap | 64 tokens |
| Similarity top-k | 3 |
| Index storage | `storage/dishtv` and `storage/techchefz` |

### MongoDB collections

The default database is `dishbot`.

| Collection | Purpose |
| --- | --- |
| `products_collection` | Product descriptions and source URLs |
| `recharge_history_collection` | Dummy and simulated recharge transactions |
| `chats_collection` | Conversation turns and workflow state checkpoints |

MongoDB stores structured records and conversation state, while the document vectors are stored in local LlamaIndex indexes.

## Observability

Arize Phoenix and OpenInference instrumentation provide visibility into:

- Intent classification and the selected route.
- Available LLM, embedding and retrieval spans.
- Execution timing and errors recorded by the instrumentation.

With Phoenix running, submit a chatbot request and open [the Phoenix dashboard](http://localhost:6006). Select the DishBot project, open a trace and inspect the `supervisor.route` span and available model and retrieval activity. The application separately tracks token usage and estimated Claude API costs.

If Phoenix is not reachable at application startup, start it and restart DishBot before testing tracing.

## Testing

Run the automated test suite:

```powershell
uv run python -m pytest -v
```

The suite covers API validation, intent routing, conversation memory, recharge confirmation and cancellation, retrieval, database interactions, provider errors and observability.

**Reported local test results after the mentor-requested refactor:**

| Result | Count |
| --- | ---: |
| Passed | 134 |
| Skipped | 5 |
| Failed | 0 |
| Warnings | 15 |

The reported warnings are dependency deprecation warnings. Optional local-model and live Anthropic tests require explicit opt-in.

To test the real local embedding model:

```powershell
$env:RUN_LOCAL_MODEL_TESTS = "1"
uv run python -m pytest tests/test_local_model.py -v
Remove-Item Env:RUN_LOCAL_MODEL_TESTS
```

To test live Claude integration (requires an approved, funded API key):

```powershell
$env:RUN_ANTHROPIC_TESTS = "1"
uv run python -m pytest tests/test_real_anthropic.py -v
Remove-Item Env:RUN_ANTHROPIC_TESTS
```

## Security and limitations

- Never commit API keys, the local `.env`, generated model files, database dumps or unredacted traces.
- This backend is intended for local demonstration. It does not implement production authentication; a supplied user ID is not proof of identity.
- Use dummy customer identifiers. Recharge and support ticket operations are simulated.
- Send retrieved documents and conversation context to Anthropic only with organisational approval.
- Share source company documents and screenshots only with authorised recipients.
- Local embedding generation has no embedding API charge; Claude generation is subject to the provider's usage charges.
- Product and support answers depend on the supplied knowledge bases. Verify current offers and service terms with DishTV.

---

**Author:** Pavan Sai Teja  
**Project:** GenAI Engineer — Router Agent Assignment  
**Repository:** [DishBot — An Agentic Support System for DishTV](https://github.com/pavan0529/-DishBot----An-Agentic-Support-System-for-DishTV)
