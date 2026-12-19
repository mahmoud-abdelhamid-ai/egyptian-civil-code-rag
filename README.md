# Egyptian Civil Code RAG

Bilingual (Arabic / English) question answering over the **Egyptian Civil Code**, grounded in article-level retrieval and built the MLOps way: versioned data, a reproducible pipeline, measured retrieval and answer quality, tracing, and a containerised API.

```text
Q:  ما هو سن الرشد؟
A:  سن الرشد إحدى وعشرون سنة ميلادية كاملة (المادة 44).
```

## Highlights

- **Corpus built from the source PDF**: 1,149 article numbers extracted with provenance (page, book, chapter, section), 56 repealed articles flagged, 1,093 in-force articles indexed as one chunk each. Extraction defects are documented, not hidden ([extraction review](docs/extraction-review.md)).
- **Retrieval**: BGE-M3 embeddings + FAISS inner-product index. On the 20-question retrieval set: **Recall@1 95%, Recall@5 100%, MRR 0.975** ([report](docs/evaluation_report.md)).
- **Generation**: Qwen2.5-3B on Ollama, answer only from the retrieved articles, cite the article, refuse when the context does not cover the question.
- **End-to-end evaluation** on 25 questions, including 5 out-of-scope ones ([report](docs/rag_evaluation.md)), plus RAGAS faithfulness / relevancy / context precision and recall.
- **Observability**: Langfuse spans for retrieval and generation on every `/ask`, MLflow latency and source metrics; self-hosted Langfuse compose file included.
- **Reproducibility**: DVC pipeline (`extract → chunk → embed → index`) with an S3-compatible remote, locked `uv` environment, CI running lint, tests and package build.
- **Serving**: FastAPI (`/ask`, `/health`) in a multi-stage, non-root Docker image next to an Ollama container; a BentoML service with streaming is also provided.

## Architecture

```mermaid
flowchart LR
    subgraph Offline["Offline pipeline (DVC)"]
        PDF[Civil Code PDF] --> EX[extract_corpus<br/>PyMuPDF]
        EX --> CH[build_chunks<br/>1 chunk per article]
        CH --> EM[build_embeddings<br/>BGE-M3]
        EM --> IX[(build_faiss<br/>FAISS IP index)]
    end
    subgraph Online["Online: rag.api"]
        Q[POST /ask] --> R[Retriever top-5]
        R --> IX
        R --> C[Bilingual context]
        C --> G[Qwen2.5-3B<br/>Ollama]
        G --> A[Answer + article sources]
    end
    Online -. spans .-> LF[Langfuse]
    Online -. metrics .-> ML[MLflow]
```

## Results

**Retrieval** (BGE-M3, top-5, 20 questions):

| Recall@1 | Recall@5 | MRR |
|---:|---:|---:|
| 95.0% | 100.0% | 0.975 |

**End-to-end RAG** (qwen2.5:3b, 25 questions, 5 of them out of scope):

| Retrieval recall | Citation accuracy | Answer correctness signal | Abstention accuracy | Unsupported number rate | Mean latency |
|---:|---:|---:|---:|---:|---:|
| 100% | 60% | 74.2% | 80% | 20% | 23.3 s |

Retrieval is solved for this set; the weak points are citation accuracy, refusing out-of-scope questions and latency. The follow-up project [civil-code-llm](https://github.com/mahmoud-abdelhamid-ai/civil-code-llm) fine-tunes the same 3B model with QLoRA on grounded and abstention examples and serves it with vLLM to address exactly those three. The evaluation set is small and focused on legal capacity (Articles 44–46); the metrics are string-based signals, not legal judgement.

## Quick start

Requires Python 3.13 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --locked
```

### Build the corpus and index

```bash
uv sync --locked --extra dvc
uv run --extra dvc --env-file .env dvc pull     # source PDF (needs a bucket key, see below)
uv run --extra dvc dvc repro                    # extract -> chunks -> embeddings -> FAISS
```

Without bucket credentials, restore the PDF from Git history instead of `dvc pull`:

```bash
git restore --source 279ef32f4e9c --worktree -- data/raw/egyption-low.pdf
```

### Run the API with Docker

```bash
# Langfuse keys for tracing (LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, LANGFUSE_HOST)
touch .env.langfuse
docker compose up --build -d
docker compose exec ollama ollama pull qwen2.5:3b

curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "ما هو سن الرشد؟"}'
```

Response: `{"question": ..., "answer": ..., "sources": ["المادة 44", ...]}`. `GET /health` reports readiness and the number of indexed articles. To self-host Langfuse, use `docker-compose.langfuse.yml` after changing the `CHANGEME` secrets.

### Run locally

```bash
ollama pull qwen2.5:3b
PYTHONPATH=src uv run uvicorn rag.api:app --port 8000
# or the BentoML service (adds a streaming endpoint):
PYTHONPATH=src uv run bentoml serve rag.bento_service:EgyptianCivilCodeRAG
```

### Evaluate

```bash
uv run python scripts/evaluate_retrieval.py              # Recall@k, MRR
uv run python scripts/evaluate_rag.py                    # end-to-end metrics -> docs/rag_evaluation.md
uv run python scripts/evaluate_ragas_observability.py    # RAGAS scores pushed to Langfuse
```

## Project structure

```text
.
|-- src/
|   |-- egyptian_civil_code_rag/extraction.py   # PDF -> article JSON + Markdown (civil-code-extract)
|   `-- rag/
|       |-- api.py              # FastAPI /ask and /health, Langfuse + MLflow instrumentation
|       |-- bento_service.py    # BentoML service with streaming
|       |-- pipeline.py         # retrieve -> build context -> generate
|       |-- retriever.py        # FAISS search
|       |-- generator.py        # Ollama chat, grounded Arabic prompt
|       |-- embeddings.py, config.py
|-- scripts/                    # build_chunks, build_embedding, build_faiss, evaluate_*, profile_*
|-- tests/                      # API, pipeline, retrieval and extraction-contract tests
|-- data/raw/                   # source PDF via DVC (.dvc pointer in Git)
|-- data/processed/             # pipeline outputs (Git-ignored) + evaluation JSON
|-- docs/                       # design, extraction reviews, evaluation reports
|-- dvc.yaml / dvc.lock         # 4-stage pipeline
|-- Dockerfile, docker-compose.yml, docker-compose.langfuse.yml
`-- .github/workflows/ci.yml    # lint, tests, build
```

## Corpus format

One JSON record per article with the handbook fields (`article_number`, `book`, `chapter`, `section`, `topic`, `text_ar`, `text_en`, `is_repealed`, `source_page`, `citation`) plus identifiers, scope, source-page continuation data, hierarchy, normalised Arabic search text, repeal details and review flags.

The extraction contains all 1,149 Code article numbers and 56 explicitly repealed records. English text is present for all 1,093 non-repealed records; Arabic text for 1,092 (99.91%), with Article 1022 flagged for review. These are coverage rates, not transcription accuracy; see [extraction review](docs/extraction-review.md), [accuracy review](docs/extraction-accuracy-review.md) and the [review checklist](docs/corpus-review-checklist.md).

## Data versioning with DVC

Git stores code and small pointer files; DVC stores the source PDF in a bucket and records the checksums that tie data to each commit.

| Data | Stored in | How to get it |
|---|---|---|
| Source PDF `data/raw/egyption-low.pdf` | DVC remote `storage`; Git holds the `.dvc` pointer | `dvc pull` |
| Corpus, chunks, embeddings, FAISS index | DVC stage outputs; `dvc.lock` pins inputs and outputs | `dvc pull` or `dvc repro` |

The remote `storage` is an IDrive e2 bucket configured in `.dvc/config`. Copy `.env.example` to `.env`, add an access key limited to this bucket and pass it with `--env-file .env`. Git ignores `.env`; never commit keys.

- **Change the extractor or a stage:** `dvc repro`, review the diff, commit together with `dvc.lock`.
- **Replace the source PDF:** `dvc add data/raw/egyption-low.pdf`, `dvc repro`, commit, then `dvc push` before `git push`.
- **Go back to an earlier version:** `git checkout <commit>` then `dvc pull`.

## Development

```bash
uv run ruff check src tests scripts
uv run pytest
uv build
```

See [CONTRIBUTING.md](CONTRIBUTING.md). Design documents: [high-level](docs/architecture/high-level-design.md) and [low-level](docs/architecture/low-level-design.md) (they describe the target design, which plans pgvector; the current implementation uses FAISS), and the [implementation plan](docs/implementation-plan.md).
