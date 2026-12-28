# RetailIQ

**Evidence-first analytics for retail data.**

RetailIQ combines transactional SQL analytics and document retrieval behind a single natural-language interface. It routes questions to constrained tools, returns the underlying aggregates and review excerpts, and exposes an execution trace so analysts can inspect how an answer was produced.

[Platform guide](PLATFORM.md) · [AWS deployment reference](deploy/README.md) · [Integration tests](https://github.com/Mohan-Koruprolu/Machine-Learning/actions/runs/52279080344) · [Public-data validation](https://github.com/Mohan-Koruprolu/Machine-Learning/actions/runs/52278583471)

## What it does

- Routes business questions to validated revenue, regional, delivery and category analytics tools.
- Retrieves review chunks using PostgreSQL full-text search and pgvector similarity with reciprocal-rank fusion.
- Supports an offline feature-hashing baseline and optional neural embeddings through Ollama.
- Orchestrates tool execution, bounded retries and evidence-linked responses with LangGraph and LangChain.
- Serves an authenticated FastAPI backend and a Streamlit interface; exposes HTTP metrics and trace instrumentation.

## Architecture

```mermaid
flowchart TD
    U[Streamlit / API client] --> A[FastAPI + bearer token]
    A --> P[LangGraph planner]
    P -. optional .-> M[Ollama / Bedrock]
    P --> T[Allowlisted tools + bounded retry]
    T --> S[Read-only SQL aggregates]
    T --> R[Hybrid retrieval]
    S --> DB[(PostgreSQL)]
    R --> V[(pgvector + full-text index)]
    S --> E[Evidence-linked answer]
    R --> E
    A --> O[Prometheus / Grafana / OTLP]
```

The model may choose tool identifiers, not arbitrary executable SQL. Analytics use read-only transactions. Knowledge chunks are persisted with a model identifier; graph state is isolated per request.

## Run locally

From the `retailiq` directory, with Docker and the Compose plugin:

```bash
python -c 'import secrets; print("DB_PASSWORD="+secrets.token_hex(24)); print("APP_API_KEY="+secrets.token_hex(24)); print("GRAFANA_PASSWORD="+secrets.token_hex(24))' > .env
chmod 600 .env
docker compose up --build -d
curl -f http://127.0.0.1:8000/ready
```

| Interface | Local address |
|---|---|
| Analytics UI | http://127.0.0.1:8501 |
| API reference | http://127.0.0.1:8000/docs |
| Prometheus | http://127.0.0.1:9090 |
| Grafana | http://127.0.0.1:3000 |
| Jaeger | http://127.0.0.1:16686 |

Try **“sales and delivery by region”** or **“reviews about damaged screen”**. Inspect the returned tool trace, SQL, aggregates and source identifiers.

The dependency-free baseline is also available:

```bash
python engine.py "Why did sales decline? Any delivery complaints?"
python -m unittest discover -v
python evaluate.py
```

## Data and verification

The synthetic seed contains 2,400 orders and 600 reviews. A separate ingestion path supports the [Olist Brazilian E-Commerce dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce), including orders, payments, product categories and review comments. Public review text is not committed to this repository.

| Check | Evidence |
|---|---|
| PostgreSQL/pgvector, graph routing, retry and API authentication | [Passing integration CI](https://github.com/Mohan-Koruprolu/Machine-Learning/actions/runs/52279080344) |
| Streamlit startup and Compose configuration | [Passing integration CI](https://github.com/Mohan-Koruprolu/Machine-Learning/actions/runs/52279080344) |
| Olist import and exact monthly aggregate comparison | [Passing public-data CI](https://github.com/Mohan-Koruprolu/Machine-Learning/actions/runs/52278583471) |

Run the integration tests against a disposable database; they modify test data. See the [platform guide](PLATFORM.md) for model settings, dataset import, observability and verification commands.

## Source layout

| File | Purpose |
|---|---|
| `workflow.py` | Stateful tool orchestration |
| `warehouse.py` | Data ingestion and bounded SQL |
| `vector_store.py` | Chunking, indexing and hybrid retrieval |
| `model_provider.py` | Optional Ollama and Bedrock adapters |
| `api.py`, `service.py` | REST API, authentication and instrumentation |
| `platform_dashboard.py` | API-backed UI |
| `integration/`, `public_data_eval.py` | Integration and data verification |
| `compose.yaml`, `deploy/` | Local stack and cloud deployment reference |

## Scope and next steps

The default vectors are feature-hashed, not learned embeddings. Live neural retrieval and Bedrock inference have not been benchmarked; the public-data check validates ingestion and aggregation, not semantic relevance or causality. The full Compose stack and AWS deployment have not been validated end to end. Further work includes independent retrieval labels, durable graph checkpoints, tenant isolation, TLS, load tests and production security review.

Developed with AI assistance. No proprietary data is required.
