from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent

REQUIRED_JSON = [
    "chunks.json",
    "index_metadata.json",
    "retrieval_results.json",
    "draft_answers.json",
    "review_overrides.json",
    "answer_audit.json",
]
REQUIRED_FILES = REQUIRED_JSON + ["final_report.md", "llm_calls.jsonl"]
STAGES = [
    "INIT",
    "INPUTS_LOADED",
    "DOCUMENTS_CHUNKED",
    "INDEX_BUILT",
    "RETRIEVAL_COMPLETE",
    "DRAFT_ANSWERS_GENERATED",
    "HUMAN_REVIEW_COMPLETE",
    "ANSWERS_AUDITED",
    "FINAL_REPORT_GENERATED",
    "VALIDATION_COMPLETE",
    "RESULTS_FINALISED",
]


def load_json(path: Path, errors: list[str]) -> Any:
    """Load a JSON artifact and collect errors instead of raising."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        errors.append(f"Missing required JSON artifact: {path.name}")
    except json.JSONDecodeError as exc:
        errors.append(f"Invalid JSON in {path.name}: {exc}")
    return None


def load_llm_calls(errors: list[str]) -> list[dict[str, Any]]:
    """Read llm_calls.jsonl and verify each log record has required fields."""
    path = ROOT / "llm_calls.jsonl"
    if not path.exists():
        errors.append("Missing llm_calls.jsonl")
        return []
    calls = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            calls.append(json.loads(line))
        except json.JSONDecodeError as exc:
            errors.append(f"Invalid JSONL in llm_calls.jsonl line {line_number}: {exc}")
    required_keys = {"stage", "query_id", "timestamp", "provider", "model", "prompt_hash", "input_artifacts", "output_artifact"}
    for index, call in enumerate(calls, start=1):
        missing = sorted(required_keys - set(call))
        if missing:
            errors.append(f"llm_calls.jsonl record {index} missing keys: {missing}")
    return calls


def require(condition: bool, errors: list[str], message: str) -> None:
    """Add a validation error when a required condition is false."""
    if not condition:
        errors.append(message)


def validate_inputs(errors: list[str]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Check that source documents, queries, and policy exist on disk."""
    docs_dir = ROOT / "documents"
    require(docs_dir.exists(), errors, "documents/ directory is missing")
    require(bool(list(docs_dir.glob("*.txt"))), errors, "documents/ must contain .txt files")
    queries = load_json(ROOT / "queries.json", errors) or {}
    policy = load_json(ROOT / "policy.json", errors) or {}
    query_items = queries.get("queries", [])
    require(isinstance(query_items, list) and bool(query_items), errors, "queries.json must contain non-empty queries list")
    require("retrieval" in policy and "answer_policy" in policy, errors, "policy.json must contain retrieval and answer_policy")
    return query_items, policy


def validate_chunks(chunks: Any, errors: list[str]) -> None:
    """Check chunk records have stable IDs, document names, ranges, and text."""
    require(isinstance(chunks, list) and bool(chunks), errors, "chunks.json must contain a non-empty list")
    required = {"chunk_id", "document_name", "start_char", "end_char", "text"}
    for chunk in chunks or []:
        require(required <= set(chunk), errors, f"Chunk missing required keys: {chunk}")
        require(isinstance(chunk.get("start_char"), int), errors, f"{chunk.get('chunk_id')}: start_char must be int")
        require(isinstance(chunk.get("end_char"), int), errors, f"{chunk.get('chunk_id')}: end_char must be int")
        require(chunk.get("start_char", 0) < chunk.get("end_char", 0), errors, f"{chunk.get('chunk_id')}: invalid char range")


def validate_retrieval(
    queries: list[dict[str, Any]],
    retrieval: Any,
    chunks: list[dict[str, Any]],
    errors: list[str],
) -> dict[str, set[str]]:
    """Check each query has retrieved chunks that exist in chunks.json."""
    require(isinstance(retrieval, list), errors, "retrieval_results.json must contain a list")
    chunk_ids = {chunk["chunk_id"] for chunk in chunks or []}
    retrieved_by_query: dict[str, set[str]] = {}
    query_ids = {query.get("query_id") for query in queries}
    for result in retrieval or []:
        query_id = result.get("query_id")
        require(query_id in query_ids, errors, f"Retrieval result has unknown query_id: {query_id}")
        retrieved = result.get("retrieved_chunks", [])
        require(bool(retrieved), errors, f"{query_id}: every query must have at least one retrieved chunk")
        ids = set()
        for item in retrieved:
            require({"chunk_id", "document_name", "rank", "retrieval_score"} <= set(item), errors, f"{query_id}: retrieved chunk missing required keys")
            require(item.get("chunk_id") in chunk_ids, errors, f"{query_id}: retrieved unknown chunk {item.get('chunk_id')}")
            ids.add(item.get("chunk_id"))
        retrieved_by_query[query_id] = ids
    for query in queries:
        require(query.get("query_id") in retrieved_by_query, errors, f"{query.get('query_id')}: missing retrieval result")
    return retrieved_by_query


def validate_drafts(
    drafts: Any,
    policy: dict[str, Any],
    retrieved_by_query: dict[str, set[str]],
    errors: list[str],
) -> None:
    """Check draft labels and citations obey the answer policy."""
    allowed = set(policy.get("answer_policy", {}).get("allowed_labels", []))
    require(isinstance(drafts, list), errors, "draft_answers.json must contain a list")
    for draft in drafts or []:
        query_id = draft.get("query_id")
        require({"query_id", "answer", "label", "citations", "reasoning_summary"} <= set(draft), errors, f"{query_id}: draft missing required keys")
        require(draft.get("label") in allowed, errors, f"{query_id}: draft label is not allowed")
        citations = set(draft.get("citations", []))
        require(citations <= retrieved_by_query.get(query_id, set()), errors, f"{query_id}: draft citations must be retrieved chunk IDs")
        if policy.get("answer_policy", {}).get("require_citations", True):
            require(bool(citations), errors, f"{query_id}: draft is missing required citations")


def validate_review(review: Any, chunks: list[dict[str, Any]], errors: list[str]) -> dict[str, list[str]]:
    """Check human-reviewed final context uses known chunk IDs."""
    require(isinstance(review, dict), errors, "review_overrides.json must contain an object")
    chunk_ids = {chunk["chunk_id"] for chunk in chunks or []}
    final_context: dict[str, list[str]] = {}
    for item in review.get("reviewed_contexts", []) if isinstance(review, dict) else []:
        query_id = item.get("query_id")
        ids = item.get("final_context_chunk_ids", [])
        require(bool(ids), errors, f"{query_id}: final reviewed context is empty")
        require(set(ids) <= chunk_ids, errors, f"{query_id}: final reviewed context contains unknown chunks")
        final_context[query_id] = ids
    for override in review.get("overrides", []) if isinstance(review, dict) else []:
        forced = override.get("forced_chunk_ids", [])
        require(set(forced) <= chunk_ids, errors, f"{override.get('query_id')}: override references unknown chunks")
    return final_context


def validate_audit(
    audits: Any,
    queries: list[dict[str, Any]],
    calls: list[dict[str, Any]],
    errors: list[str],
) -> None:
    """Check audits are one-per-query and each query has audit call logs."""
    require(isinstance(audits, list), errors, "answer_audit.json must contain a list")
    query_ids = {query.get("query_id") for query in queries}
    audit_ids = {audit.get("query_id") for audit in audits or []}
    require(audit_ids == query_ids, errors, "answer_audit.json must contain one audit per query")
    for audit in audits or []:
        query_id = audit.get("query_id")
        require({"query_id", "audit_label", "support_assessment", "citation_check", "hallucination_risk", "recommended_fix"} <= set(audit), errors, f"{query_id}: audit missing required keys")
        require(audit.get("audit_label") in {"pass", "fail"}, errors, f"{query_id}: invalid audit_label")
        require(audit.get("hallucination_risk") in {"low", "medium", "high"}, errors, f"{query_id}: invalid hallucination_risk")
    for query_id in query_ids:
        draft_calls = [call for call in calls if call.get("stage") == "DRAFT_ANSWERS_GENERATED" and call.get("query_id") == query_id]
        audit_calls = [call for call in calls if call.get("stage") == "ANSWERS_AUDITED" and call.get("query_id") == query_id]
        require(len(draft_calls) == 1, errors, f"{query_id}: expected exactly one Stage 1 draft LLM call record")
        require(len(audit_calls) == 1, errors, f"{query_id}: expected exactly one Stage 2 audit LLM call record")


def validate_stage_order(calls: list[dict[str, Any]], errors: list[str]) -> None:
    """Check stage artifacts exist and chunking happened before LLM logging."""
    stage_files = []
    artifacts_dir = ROOT / "artifacts"
    for index, stage in enumerate(STAGES):
        path = artifacts_dir / f"{index:02d}_{stage.lower()}.json"
        require(path.exists(), errors, f"Missing stage artifact: {path.relative_to(ROOT)}")
        stage_files.append(path)
    if stage_files:
        chunk_time = (ROOT / "chunks.json").stat().st_mtime if (ROOT / "chunks.json").exists() else 0
        llm_time = (ROOT / "llm_calls.jsonl").stat().st_mtime if (ROOT / "llm_calls.jsonl").exists() else 0
        require(chunk_time <= llm_time, errors, "chunking must happen before any LLM call log")


def validate_final_report(final_context: dict[str, list[str]], errors: list[str]) -> None:
    """Check the final report includes required sections and reviewed context."""
    path = ROOT / "final_report.md"
    if not path.exists():
        errors.append("Missing final_report.md")
        return
    report = path.read_text(encoding="utf-8")
    required_sections = [
        "Retrieval Summary",
        "Query-by-Query Results",
        "Reviewed Overrides",
        "Audit Findings",
        "Failure Modes Observed",
        "Recommended Improvements",
    ]
    for section in required_sections:
        require(f"## {section}" in report, errors, f"final_report.md missing section: {section}")
    for query_id, chunk_ids in final_context.items():
        require(query_id in report, errors, f"final_report.md missing query {query_id}")
        for chunk_id in chunk_ids:
            require(chunk_id in report, errors, f"final_report.md does not reflect reviewed context chunk {chunk_id}")


def validate_index_metadata(metadata: Any, errors: list[str]) -> None:
    """Check index metadata records the retrieval mode and TF-IDF algorithm."""
    require(isinstance(metadata, dict), errors, "index_metadata.json must contain an object")
    require(metadata.get("selected_mode") in {"tfidf", "keyword"}, errors, "index_metadata.json must record selected retrieval mode")
    require(metadata.get("index_algorithm") == "scikit-learn TfidfVectorizer", errors, "index_metadata.json must record TF-IDF index algorithm")


def validate() -> list[str]:
    """Run every repository validation check and return all failures."""
    errors: list[str] = []
    queries, policy = validate_inputs(errors)
    for name in REQUIRED_FILES:
        require((ROOT / name).exists(), errors, f"Missing required artifact: {name}")

    artifacts = {name: load_json(ROOT / name, errors) for name in REQUIRED_JSON}
    calls = load_llm_calls(errors)
    chunks = artifacts.get("chunks.json") or []
    validate_chunks(chunks, errors)
    validate_index_metadata(artifacts.get("index_metadata.json"), errors)
    retrieved_by_query = validate_retrieval(queries, artifacts.get("retrieval_results.json"), chunks, errors)
    validate_drafts(artifacts.get("draft_answers.json"), policy, retrieved_by_query, errors)
    final_context = validate_review(artifacts.get("review_overrides.json"), chunks, errors)
    validate_audit(artifacts.get("answer_audit.json"), queries, calls, errors)
    validate_stage_order(calls, errors)
    validate_final_report(final_context, errors)
    return errors


def main() -> int:
    """CLI entrypoint for validation."""
    errors = validate()
    result = {"valid": not errors, "errors": errors}
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
