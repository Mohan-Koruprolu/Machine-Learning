# RetailIQ v2 — production-oriented applied AI platform

The original standard-library demo remains available. This version adds a service architecture with persistent PostgreSQL/pgvector, LangGraph state transitions, typed LangChain tools, bounded retries, a FastAPI backend, Streamlit client, Docker Compose, Prometheus, Grafana, OpenTelemetry and optional model providers. The stack is designed for local development and experimentation; commercial deployment has not been validated.

## Run the full platform locally

Prerequisites: Docker with the Compose plugin, free ports 8000, 8501, 9090, 3000 and 16686. Run one project at a time or remap host ports. From this directory:

```bash
# Generate local-only random values; the resulting file is ignored by git.
python -c 'import secrets; print("DB_PASSWORD="+secrets.token_hex(24)); print("APP_API_KEY="+secrets.token_hex(24)); print("GRAFANA_PASSWORD="+secrets.token_hex(24))' > .env
chmod 600 .env
docker compose up --build -d
docker compose ps
curl -f http://127.0.0.1:8000/ready
```

Open Streamlit http://127.0.0.1:8501, API docs http://127.0.0.1:8000/docs, Prometheus http://127.0.0.1:9090, Grafana http://127.0.0.1:3000 (admin and generated password), or Jaeger http://127.0.0.1:16686. Grafana is provisioned with HTTP throughput, p95 latency, server error rate and scrape health. Requests produce HTTP trace spans through the OTLP collector; individual LLM/tool spans are not implemented. Stop services with `docker compose down`; use `-v` only if you intend to delete data.

The seed initializes 2,400 synthetic orders and 600 reviews if the warehouse is empty. Try "sales and delivery by region" or "reviews about damaged screen". The API returns tool traces, actual SQL, aggregates and retrieved chunk IDs. The deterministic answer derives numeric summaries from executed query results.

## Architecture

```mermaid
flowchart TD
    UI[Streamlit or API client] --> API[FastAPI / Bearer authentication]
    API --> GRAPH[LangGraph / bounded state and retries]
    GRAPH --> TOOL[Validated LangChain tools]
    TOOL --> DB[(PostgreSQL and pgvector)]
    GRAPH -. optional tool selection .-> MODEL[Ollama or AWS Bedrock]
    GRAPH --> REPORT[Evidence-linked response]
    API --> PROM[Prometheus]
    PROM --> GRAF[Grafana]
    API --> OTLP[OTLP / Jaeger]
```

Graph checkpoints are isolated in memory per investigation; persistent incident or knowledge data lives in PostgreSQL. Durable cross-process graph resume, multi-tenant RBAC, distributed rate limiting and TLS termination are not implemented. Use a separate database migration role and restricted runtime role outside the local demo.

## Model providers

The offline baseline does not require a model or API key. Feature-hashed vectors are a reproducible lexical baseline, not learned embeddings. The persistent vector index stores a model identifier; reindex when changing embedding providers. In a local Python environment, set OLLAMA_URL and OLLAMA_MODEL to enable generation-based tool selection; set OLLAMA_EMBED_MODEL to a model that supports 256-dimensional output and re-run ingestion. For containers, configure an explicitly reachable Ollama endpoint and pass the relevant variables to the init/API service; the host loopback is not reachable from inside a container. The provided Compose defaults use the offline embedding baseline. To use Bedrock set BEDROCK_MODEL_ID, configure AWS credentials via an authorized IAM role, and use the [cloud guide](deploy/README.md). Real model inference, neural retrieval quality and provider latency remain unverified.

## Data and evaluation

- [Olist Brazilian E-Commerce Public Dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce): download to a local directory and run `python public_data_eval.py /path/to/csvs --limit 2500` with DATABASE_URL configured. Import intentionally replaces the current retail dataset. Orders are delivered orders with payment and delivery dates; order-level category uses the first item; revenue is total payments in BRL (not profit). CSV data is not committed. Review text can still contain personal data even after basic redaction; review licensing, access and retention.
- S3 import: `python s3_ingest.py s3://bucket/prefix --limit 10000`.
- The [public data CI run](https://github.com/Mohan-Koruprolu/Machine-Learning/actions/runs/52278583471) passed import and exact monthly aggregate comparison for the configured sample. It does not establish semantic retrieval accuracy.

Run the standard-library tests with `python -m unittest discover -v`. For v2, install requirements, set DATABASE_URL to a disposable PostgreSQL/pgvector database and APP_API_KEY to a local test value, then run `python -m unittest discover -s integration -v`. Integration tests modify their test database, so never point them at production. [Platform CI](https://github.com/Mohan-Koruprolu/Machine-Learning/actions) provisions pgvector and validates API behavior, the graph, vector search and Compose configuration.

## Deployment and engineering trade-offs

See [AWS ECS deployment reference](deploy/README.md). It creates no AWS resources until explicitly deployed, and requires existing VPC, RDS, ECR and Secrets Manager infrastructure. The template has not been deployed to a live AWS account.

- Why static SQL tools instead of arbitrary generated SQL? The database execution boundary is predictable and prevents generated write statements.
- Why bounded retries and isolated checkpoints? Failure remains observable without unbounded agent loops or cross-request memory leaks.
- Why hybrid retrieval? Lexical exact matches and vector similarity offer complementary rankings; measure them independently on a labeled corpus.
- Why abstention? A plausible correlation is not proof, and missing evidence should not be filled by a model.
- What remains before public production: identity/tenant isolation, durable checkpoints, TLS ingress, dependency pinning/lockfiles and security scanning, load and cost tests, independently labeled evaluation, and live cloud/model verification.

Developed with AI assistance. Refer to the linked CI runs for verified behavior.
