# RAG Contradiction Analyzer

FastAPI service for RAG with contradiction analysis between sources.

## Project tree

```
/app
  /main.py             # FastAPI endpoints: /health, /ingest, /query, /sources/*, /resolver/*
  /config.py           # Environment-driven settings
  /rag
    store.py           # Chroma vector store wrapper + fallback + source management
    answer.py          # Final answer generation (Groq/OpenAI-compatible)
  /ingest
    parser.py          # Upload parsing
    chunker.py         # Text chunking
  /nlp
    claims.py          # Claim extraction (Groq, fallback heuristic)
    contradiction.py   # NLI contradiction detector (Groq, fallback heuristic)
    scoring.py         # Source scoring factors (year/doc_type/authority)
    resolver_settings.py # Runtime weights manager (default/file/manual/tuned)
    resolver.py        # Conflict resolution + explainable weighted decision
    tuning.py          # Grid-search tuning for resolver
  /utils
    text.py            # Text + JSON parsing helpers
/scripts
  tune_resolver.py     # CLI tuning script
/data
  /raw                 # Input documents
  /demo                # Demo dataset + test cases (RU)
/storage
  /chroma              # Chroma persistence
/tests
  test_chunker.py
  test_health.py
Dockerfile
docker-compose.yml
README.md
.env.example
requirements.txt
```

## Core components and flow

1. `/ingest`
- Parse uploaded file (`parsers/extract.py`, supports TXT/MD/PDF/DOCX)
- Split into chunks (`ingest/chunker.py`)
- Store vectors in Chroma (`rag/store.py`)
- Ingest modes:
  - `append` (always add)
  - `dedup` (skip duplicated chunks for the same `source_id`)
  - `replace` (delete source chunks and index again)

2. `/query`
- Retrieve top-k chunks from Chroma
- Extract claims (`nlp/claims.py`)
- Run contradiction detection (`nlp/contradiction.py`)
- Build conflict summary and weighted decision (`nlp/resolver.py`)
- Generate explainable answer with source IDs (`rag/answer.py`)

3. Resolver scoring formula
- `score(d) = w_year * year_score + w_doc_type * doc_type_score + w_authority * authority_score`
- delta-rule:
  - if `score(A) - score(B) > delta`: choose `A`
  - if `score(B) - score(A) > delta`: choose `B`
  - else: choose `both`

## Model examples

### Vector search / embeddings
- `default` (Chroma built-in embedding function)
- `text-embedding-3-small` / `text-embedding-3-large` (if switching to OpenAI embeddings)
- `BAAI/bge-m3`

### NLI contradiction
- Groq/OpenAI-compatible LLM prompt-based NLI (implemented)
- HF alternatives:
  - `facebook/bart-large-mnli`
  - `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`

### Generation
- Groq: `llama-3.3-70b-versatile` (default in this repo)
- Other common options: `llama-3.3-70b-versatile`, `mixtral-8x7b-32768`

## Example JSON response

```json
{
  "answer": "...with [source_id] citations...",
  "run_mode": "full",
  "components_enabled": {"claims": true, "nli": true, "resolver": true, "answer": true},
  "resolver_settings_effective": {
    "weights": {"w_year": 0.34, "w_doc_type": 0.33, "w_authority": 0.33},
    "delta": 0.1,
    "weights_source": "tuned",
    "weights_version": "abcd1234"
  },
  "sources": [
    {
      "source_id": "doc-1",
      "source_title": "Source title",
      "source_url": "https://example.org",
      "chunk_id": 0
    }
  ],
  "claims": [
    {
      "claim": "Claim text",
      "source_id": "doc-1",
      "chunk_id": 0,
      "method": "groq_chat"
    }
  ],
  "contradictions": [
    {
      "claim_a": {"claim": "A", "source_id": "doc-1"},
      "claim_b": {"claim": "B", "source_id": "doc-2"},
      "label": "contradiction",
      "score": 0.79,
      "reason": "semantic_negation"
    }
  ],
  "resolution": {
    "summary": "Conflicting claims were detected across sources.",
    "confidence": 0.71,
    "dominant_source": "doc-1",
    "conflict_count": 1,
    "source_stats": {
      "doc-1": {"support_claims": 4, "conflicts": 1, "reliability": 0.8}
    }
  },
  "conflict_resolution": {
    "decision": "A",
    "scores_by_source": []
  },
  "meta": {
    "vector_backend": "chroma",
    "retrieved": 5,
    "top_k": 5
  }
}
```

## Local run

```bash
cd /home/rabdel/projects/testProjects
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```

Set `GROQ_API_KEY` in `.env`, then run:

```bash
set -a
source .env
set +a
uvicorn app.main:app --host 0.0.0.0 --port 8080 --reload
```

## Docker run

```bash
cd /home/rabdel/projects/testProjects
export GROQ_API_KEY=your_key_here
docker compose up --build
```

## API usage

Health:

```bash
curl http://localhost:8080/health
```

If Groq is connected, `llm.claims_enabled`, `llm.nli_enabled`, and `llm.answer_enabled`
in `/health` should be `true`.

Ingest:

```bash
curl -X POST http://localhost:8080/ingest \
  -F "file=@data/raw/sample.txt" \
  -F "source_id=doc-1" \
  -F "source_title=Sample source" \
  -F "source_url=https://example.org" \
  -F "source_doc_type=review" \
  -F "source_authority=0.74" \
  -F "authority_method=manual" \
  -F "mode=dedup"
```

Source management:

```bash
# List indexed sources
curl http://localhost:8080/sources

# Delete a source by source_id
curl -X DELETE http://localhost:8080/sources/doc-1

# Reindex source (replace old chunks with new file content)
curl -X POST http://localhost:8080/sources/reindex \
  -F "file=@data/raw/sample.txt" \
  -F "source_id=doc-1" \
  -F "source_title=Sample source" \
  -F "source_url=https://example.org" \
  -F "source_doc_type=review" \
  -F "source_authority=0.75" \
  -F "authority_method=manual"
```

Resolver settings:

```bash
# get current weights/delta
curl http://localhost:8080/resolver/settings

# set manual weights
curl -X POST http://localhost:8080/resolver/settings \
  -H "Content-Type: application/json" \
  -d '{"w_year":0.34,"w_doc_type":0.33,"w_authority":0.33,"delta":0.1}'

# run tuning with dataset upload
curl -X POST http://localhost:8080/resolver/tune \
  -F "dataset_file=@data/demo/resolver_tuning_dataset.json" \
  -F "seed=42" \
  -F "dev_ratio=0.3" \
  -F "step=0.05" \
  -F "delta_min=0.0" \
  -F "delta_max=0.3" \
  -F "delta_step=0.05"
```

Query:

```bash
curl -X POST http://localhost:8080/query \
  -H "Content-Type: application/json" \
  -d '{"question":"What conflicts exist?","top_k":5,"language":"en","mode":"full"}'
```

`language` can be:
- `ru` (force Russian output)
- `en` (force English output)
- `auto` (detect from question text, default)

`mode` can be:
- `full` (default)
- `rag_baseline` (no claims/NLI/resolver)
- `year_only`
- `doc_type_only`
- `no_authority`

You can also pass mode via header: `X-Run-Mode: rag_baseline`.

## Demo cases (RU) without manual ingest each restart

The app can auto-bootstrap demo documents at startup from `data/demo/manifest.json`.

Environment flags:

```bash
DEMO_BOOTSTRAP_ENABLED=true
DEMO_BOOTSTRAP_MANIFEST=data/demo/manifest.json
DEMO_BOOTSTRAP_ON_EMPTY_ONLY=true
RELEVANCE_SCORE_RATIO=0.98
RELEVANCE_MIN_OVERLAP_TOKENS=2
RESOLVER_WEIGHTS_FILE=storage/resolver_weights.json
RESOLVER_DEFAULT_W_YEAR=0.34
RESOLVER_DEFAULT_W_DOC_TYPE=0.33
RESOLVER_DEFAULT_W_AUTHORITY=0.33
RESOLVER_DEFAULT_DELTA=0.1
RESOLVER_WEIGHTS_SOURCE=default
RESOLVER_YEAR_HALF_LIFE=6.0
RESOLVER_TUNING_REPORT_FILE=storage/resolver_tuning_report.json
```

Quick checks:

1. Start backend.
2. Verify bootstrap status:

```bash
curl http://localhost:8080/health
```

`demo_bootstrap.status` should be `ok`, `partial`, or `skipped`.

3. (Optional) Reload demo dataset manually:

```bash
curl -X POST "http://localhost:8080/demo/reload"
```

4. Run ready-made RU test cases:

```bash
cd /home/rabdel/projects/testProjects
./data/demo/run_demo_cases.sh
```

Mode comparison cases:

```bash
python3 data/demo/run_demo_cases.py --api http://localhost:8080 --cases data/demo/query_cases.modes.ru.json
```

It prints `PASS/FAIL` for each case, methods used (`claims`, `nli`, `answer`),
and saves reproducible quality report to:

- `data/demo/quality_report.latest.json`
- `data/demo/error_analysis.latest.json`

The report contains:
- case-level diagnostics
- pass rate
- conflict detection metrics: `accuracy`, `precision`, `recall`, `f1`
- error typology with example case ids (`retrieval_error`, `claim_extraction_error`, `nli_error`, `resolver_ambiguity`, `metadata_missing`)

Resolver tuning via CLI:

```bash
cd /home/rabdel/projects/testProjects
python3 scripts/tune_resolver.py \
  --dataset data/demo/resolver_tuning_dataset.json \
  --weights-out storage/resolver_weights.json \
  --report-out storage/resolver_tuning_report.json
```
