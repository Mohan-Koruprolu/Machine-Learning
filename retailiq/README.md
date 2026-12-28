# RetailIQ — evidence-first enterprise data intelligence

**[V2 platform: LangGraph, PostgreSQL/pgvector, FastAPI, Docker, observability and AWS reference](PLATFORM.md)**

The sections below document the original offline baseline; the V2 guide describes the upgraded platform and its verification boundaries.

**A portfolio prototype for governed analytics over structured transactions and unstructured reviews.** Ask a business question, inspect which tools ran, verify the resulting SQL aggregates and review citations, then export the investigation. Not affiliated with Apple.

## Try it in 60 seconds

Python 3.10+; the CLI, tests and benchmark use only the standard library.

```bash
cd retailiq
python engine.py "Why did sales decline? Any delivery complaints?"
python -m unittest discover -v
python evaluate.py
```

The seed is deterministic: 2,400 synthetic orders and 600 synthetic reviews across six months. June prices are deliberately reduced and West has elevated late-delivery probability. These are injected patterns, not real business findings.

## Interactive demo

```bash
python -m venv .venv
source .venv/bin/activate
pip install "streamlit>=1.40,<2"
streamlit run dashboard.py --server.address 127.0.0.1
```

Optional: install Ollama locally, pull a generation model and an embedding model, then start the dashboard or CLI with:

```bash
export OLLAMA_MODEL=qwen2.5:3b
export OLLAMA_EMBED_MODEL=nomic-embed-text
python engine.py "Which region has delivery complaints?"
```

The generation model proposes tool identifiers; the runtime validates them. The embedding model adds cosine-based semantic retrieval to lexical retrieval. Neither model is required. The local Ollama endpoint is fixed to loopback. Model availability, performance and retrieval accuracy depend on the installed model and are not validated by the offline tests.

## Architecture

```mermaid
flowchart TD
    U[CLI / Streamlit] --> P[Planner: rules or local LLM]
    P --> G[Tool allowlist]
    G --> S[Read-only SQL analytics]
    G --> R[Hybrid review retrieval]
    S --> D[(SQLite orders and reviews)]
    R --> D
    R -. optional .-> E[Local embedding model]
    S --> A[Evidence assembler]
    R --> A
    A --> O[Grounded report and JSONL audit]
```

| Layer | Implemented approach |
|---|---|
| Data | SQLite, repeatable seed, integer cents, monthly index |
| Planning | Rule baseline, optional Ollama JSON tool selection |
| Query guard | Static SQL templates, read-only URI, query-only pragma |
| Retrieval | TF-IDF cosine and token coverage; optional neural fusion |
| Synthesis | Deterministic source-linked output; no invented figures |
| Interface | CLI and Streamlit dashboard with tables and chart |
| Evaluation | Route accuracy, evidence hit rate, latency, regression tests |

## Demo walkthrough

1. Ask **Why did sales decline? Any delivery complaints?** Inspect monthly revenue and retrieved review text.
2. Ask **Which region has late delivery?** Inspect the ranked delivery table.
3. Ask **Reviews about damaged package**. Inspect review identifiers and retrieval scores.
4. Ask an unsupported question: the offline planner abstains. Try an invalid LLM tool identifier: the allowlist rejects it.

## Evaluation and limitations

Run `python evaluate.py` for measured results on the supplied acceptance cases. They test known routes and evidence presence, not independent real-world retrieval quality or causal reasoning. The synthetic review vocabulary is intentionally small. The optional neural mode is not benchmarked by the default offline run. SQL is bounded semantic-tool routing, not arbitrary natural-language-to-SQL generation. SQLite is a local warehouse stand-in, not a distributed warehouse. The audit file stores question text; use only non-sensitive data. Local demo only: no authentication, tenant isolation, AWS deployment or production monitoring is claimed.

## Engineering roadmap

- Ingest a public retail dataset (e.g. Olist) with provenance and schema validation.
- Move to PostgreSQL/pgvector and evaluate retrieval on held-out paraphrases and multilingual text.
- Add authenticated API, access controls, data retention, tracing, and cloud deployment.
- Compare planner variants, semantic retrieval ablations and latency/cost under realistic load.

## Interview discussion

Why constrain SQL generation? Why store currency as cents? Why separate retrieved evidence from conclusions? What happens when a model is unavailable or returns a malicious tool name? How would you migrate from SQLite to a warehouse and evaluate retrieval quality on unfamiliar questions?

This is an AI-assisted portfolio implementation; review and extend it before representing it as independently authored work.
