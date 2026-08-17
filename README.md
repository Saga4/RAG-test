# Replayable Mini RAG Pipeline

This repository implements the staged RAG challenge from `prompts/prompt1.md` and `prompts/prompt2.md`.

The pipeline is deliberately small and inspectable: plain Python functions, deterministic character chunking, sklearn TF-IDF retrieval, separate draft generation and audit stages, a human review checkpoint, JSON artifacts, and an LLM call log.

## Run

Deterministic local sample run:

```bash
python3 main.py
python3 validate.py
```

Validation shortcut:

```bash
make validate
```

Use Azure OpenAI/Foundry generation explicitly, using `.env`:

```bash
python3 main.py --llm-mode azure
```

Use the interactive human review checkpoint:

```bash
python3 main.py --interactive-review
```

## Artifact Map

The artifact that answers "which chunks were retrieved for each question?" is `retrieval_results.json`.

| Artifact | Purpose |
| --- | --- |
| `chunks.json` | Deterministic chunks with `chunk_id`, `document_name`, `start_char`, `end_char`, and `text`. |
| `index_metadata.json` | Retrieval mode, index algorithm, feature count, document count, and chunk count. |
| `retrieval_results.json` | One record per `query_id`, with retrieved chunk IDs, document names, ranks, and retrieval scores. |
| `draft_answers.json` | One draft answer per `query_id`, with label, answer, citations, and reasoning summary. |
| `review_overrides.json` | Human review result and final context chunk IDs used by audit. |
| `answer_audit.json` | One audit record per `query_id`, after review, with pass/fail and hallucination risk. |
| `retrieval_metrics.json` | Recall@k and hit@k when queries include expected evidence annotations. |
| `evaluation_metrics.json` | Supported rate, audit pass rate, grounding verification rate, validation pass rate, and validation check counts. |
| `final_report.md` | Human-readable retrieval, review, audit, failure mode, and recommendation report. |
| `llm_calls.jsonl` | One JSONL record for every draft, audit, and revised-answer generation call. |
| `artifacts/*.json` | Stage contract artifacts for the full state machine. |

## Sample Retrieval Results

Current sample run over the prompt fixture:

| Query | Top retrieved chunks |
| --- | --- |
| Q1 | `product_overview_chunk_1`, `security_chunk_1`, `product_overview_chunk_2` |
| Q2 | `product_overview_chunk_2`, `product_overview_chunk_1`, `security_chunk_1` |
| Q3 | `billing_chunk_1`, `security_chunk_1`, `product_overview_chunk_2` |
| Q4 | `security_chunk_1`, `product_overview_chunk_2`, `product_overview_chunk_1` |

## Sample Metrics

These values are generated in `evaluation_metrics.json` and `retrieval_metrics.json` after `python3 main.py`.

| Metric | Result |
| --- | ---: |
| Recall@k | 100% |
| Supported answer rate | 100% |
| Audit pass rate | 100% |
| Grounding verification rate | 100% |
| Validation pass rate | 100% |
| Validation checks passed | 7 / 7 |
| Validation checks failed | 0 / 7 |

```text
Recall@k              | #################### | 100%
Supported rate        | #################### | 100%
Audit pass rate       | #################### | 100%
Grounding verified    | #################### | 100%
Validation pass rate  | #################### | 100%
```

Grounding verification means each answer has citations, those citation IDs were retrieved for the same query, those citation IDs remained in the reviewed final context, and the audit passed.

## Validation

`python3 validate.py` checks that required artifacts exist, JSON files are valid, every query has retrieval results, draft labels are allowed, draft citations reference retrieved chunks, audit calls are one-per-query, review context is reflected in the report, and stage artifacts exist.

Latest sample validation:

```json
{
  "errors": [],
  "valid": true
}
```
