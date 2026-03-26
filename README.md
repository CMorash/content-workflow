# Content Brief-to-Draft LLM Workflow

A self-contained Python module implementing an end-to-end content generation pipeline: **topic → retrieval → grounded draft with inline citations → rubric-based evaluation**. Built as a code sample demonstrating production-grade LLM workflow design — structured I/O via Pydantic, retry logic with exponential backoff, per-step latency instrumentation, and a dual retrieval strategy (TF-IDF + Google Embedding API). No orchestration frameworks; every layer is transparent and testable.

---

## Quick Start

### Prerequisites

- Python 3.11+
- A [Google AI Studio](https://aistudio.google.com/) API key (free tier — Gemini 2.5 Flash)

### Setup

```bash
cd content-workflow
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Create a `.env` file in the project root (already `.gitignore`d):

```bash
echo 'GOOGLE_API_KEY=your-key-here' > .env
```

### Run the workflow

```bash
# Default: TF-IDF retrieval, Gemini 2.5 Flash, formatted output
python run.py "How topic clusters improve SEO performance"

# With Google's Embedding API for semantic retrieval
python run.py "Content audit methodology" --retriever embedding

# JSON output for programmatic use
python run.py "E-E-A-T content guidelines" --json --top-k 3

# See all options
python run.py --help
```

### Run tests

```bash
pytest                    # all tests
pytest --cov=. --cov-report=term-missing   # with coverage
```

---

## Architecture

```
┌──────────────┐     ┌────────────────────┐     ┌──────────────────┐     ┌────────────────┐
│ Topic Brief  │────▸│  Retrieval (top-k)  │────▸│  Draft Generation│────▸│  Rubric Eval   │
│              │     │  TF-IDF / Embedding │     │  w/ Citations    │     │  (4 criteria)  │
└──────────────┘     └────────────────────┘     └──────────────────┘     └────────────────┘
                              │                          │                        │
                        corpus.py                  prompts.py               prompts.py
                        models.py                  workflow.py              workflow.py
```

### File Structure

| File | Responsibility |
|------|---------------|
| `models.py` | Pydantic models for all pipeline inputs and outputs |
| `corpus.py` | Curated corpus of 15 passages + TF-IDF and Embedding retriever implementations |
| `prompts.py` | All prompt templates, separated from execution logic |
| `workflow.py` | Pipeline orchestration: retrieval → generation → eval, with retry and latency tracking |
| `run.py` | CLI entry point with human-readable and JSON output modes |
| `tests/` | pytest suite — retrieval, generation, and eval, all with mocked LLM calls |

---

## Design Choices

### Why Gemini 2.5 Flash

Gemini 2.5 Flash offers a strong quality-to-cost ratio for content generation workloads. Its generous free tier makes the workflow runnable without spend, and the `response_mime_type="application/json"` parameter enables structured JSON output for the evaluation step — eliminating the fragile regex parsing that free-form responses would require. For a production system doing high-volume content generation, model selection becomes a cost/quality optimization problem; the workflow is model-agnostic by design (the `--model` flag makes this swappable).

### Why Dual Retrieval: TF-IDF (Default) + Embedding API

The workflow ships with two retrieval strategies behind a shared `Retriever` protocol:

- **TF-IDF with cosine similarity** (default) — Zero API dependency. Uses scikit-learn's `TfidfVectorizer` with (1,2)-gram range to capture meaningful multi-word phrases like "topic cluster" or "link building." For a corpus of 15 passages, TF-IDF is honest and effective — the ranking quality is high when queries share vocabulary with the source text, which is the expected use case.

- **Google Embedding API** (`gemini-embedding-001`) — Semantic vector search via the same API key. Higher-quality matching for paraphrased or conceptually related queries where exact keyword overlap is low. Corpus embeddings are computed lazily and cached in-memory for the session.

The dual approach reflects a real production pattern: start with the simplest retrieval that works, then upgrade to semantic search when the use case demands it. The `Retriever` protocol makes this a one-line config change, and TF-IDF's offline nature means tests never hit an API.

### Why Prompts Are in a Separate Module

Prompt templates are the most frequently changed artifact in an LLM system. Separating them from execution logic enables:

- **Independent review** — prompt changes can be reviewed without touching pipeline code
- **Version control clarity** — diffs in `prompts.py` are immediately identifiable as prompt engineering changes
- **Testability** — prompt construction functions are unit-testable (assert that key elements appear in the rendered prompt)
- **Reuse** — the same prompt templates can serve multiple execution backends (sync, async, batch)

This mirrors how production teams manage prompt libraries aligned to brand voice and channel, which is explicitly called out in the job description.

### Why a Second LLM Call for Evaluation

The evaluation step uses a separate LLM call rather than asking the generation model to self-evaluate inline. This is intentional:

1. **Role separation** — The generator's job is to write well; the evaluator's job is to judge critically. Combining these creates conflicting incentive pressure in the prompt.
2. **Independent temperature** — Generation uses `temperature=0.7` for creative variation; evaluation uses `temperature=0.0` for deterministic scoring. These are fundamentally different operating modes.
3. **Structured output** — The eval call uses `response_mime_type="application/json"` to guarantee parseable JSON scores. Mixing this constraint into a free-text generation prompt degrades both outputs.
4. **Production alignment** — Real content quality systems run evaluation as a downstream step, often with a different (sometimes stronger) model than the generator. This architecture supports that naturally.

### Why In-Memory Corpus with Real Sources

The corpus contains 15 curated passages about content marketing and SEO, sourced from well-known publications (Google Search Central, HubSpot, Moz, Ahrefs, Content Marketing Institute, Semrush, and others). Each passage carries full attribution: title, source organization, and URL.

This design choice balances several concerns:

- **Self-contained** — No external data downloads, no database setup, no network dependency for the corpus itself. The workflow runs with a single API key.
- **Credible citations** — When the LLM generates `[1]` or `[3]`, it's referencing a real publication with a real URL, not synthetic placeholder text.
- **Domain-relevant** — The corpus covers the same content marketing and SEO domain the target role operates in, making the demo output directly legible to reviewers.
- **Honest retrieval** — 15 passages is enough to exercise real ranking behavior (TF-IDF actually differentiates between queries) without pretending to be a production-scale vector store.

---

## Trade-offs & Known Limitations

| Decision | Trade-off |
|----------|-----------|
| **In-memory corpus** | Limited to ~15 passages. A real system would use a vector database (Qdrant, Pinecone, pgvector) with dynamic document ingestion. |
| **TF-IDF default** | Lexical matching only — fails on paraphrased queries with no keyword overlap. The embedding retriever addresses this but requires an API call. |
| **Synchronous pipeline** | Each stage runs sequentially. At scale, retrieval and LLM calls should be async (`asyncio` / `httpx`) to improve throughput. |
| **Single-model eval** | The same model generates and evaluates. In production, using a stronger model for evaluation (or human-in-the-loop review) provides better quality signal. |
| **No caching** | LLM responses are not cached. Repeated identical briefs re-run the full pipeline. A production system would cache at the retrieval and generation layers. |
| **No streaming** | The CLI waits for complete responses. Streaming would improve perceived latency for interactive use cases. |

---

## V2 Roadmap

If extending this into a production system, the next iterations would add:

1. **Async execution** — Convert LLM calls to async (`google-genai` supports this) with `asyncio.gather` for parallel eval. This is the single biggest latency win.
2. **Vector database integration** — Replace the in-memory corpus with Qdrant or pgvector for dynamic document ingestion, chunking, and scalable retrieval.
3. **Human-in-the-loop review queue** — Route drafts below an eval score threshold to a review queue (Celery + Redis) rather than auto-publishing. The eval scores become the routing signal.
4. **Prompt versioning** — Track prompt template versions alongside output quality metrics to measure the impact of prompt changes over time.
5. **Cost tracking** — Instrument token usage per call (input + output tokens) and compute $/draft to inform model selection and prompt optimization.
6. **Multi-stage revision loop** — Add a revision step where eval feedback is fed back to the generator for targeted improvements before final output.
7. **Streaming output** — Use Gemini's streaming API for real-time draft display in frontend integrations.

---

## Author

**Cale Morash** — [calem810@gmail.com](mailto:calem810@gmail.com) · [calemorash.ca](https://calemorash.ca)
