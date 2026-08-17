from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


ROOT = Path(__file__).resolve().parent
DOCUMENTS_DIR = ROOT / "documents"
QUERIES_PATH = ROOT / "queries.json"
POLICY_PATH = ROOT / "policy.json"
STAGE_ARTIFACTS_DIR = ROOT / "artifacts"
LLM_CALLS_PATH = ROOT / "llm_calls.jsonl"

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

REQUIRED_ROOT_ARTIFACTS = [
    "chunks.json",
    "index_metadata.json",
    "retrieval_results.json",
    "draft_answers.json",
    "review_overrides.json",
    "answer_audit.json",
    "final_report.md",
    "llm_calls.jsonl",
]


class PipelineError(RuntimeError):
    """Raised when the pipeline cannot safely continue."""

    pass


def utc_now() -> str:
    """Return the current UTC time in a stable ISO format."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def write_json(path: Path, payload: Any) -> None:
    """Write a readable JSON artifact to disk."""
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def load_json(path: Path) -> Any:
    """Load a required JSON file and fail with a useful message if it is bad."""
    if not path.exists():
        raise PipelineError(f"Required input missing: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise PipelineError(f"Invalid JSON in {path}: {exc}") from exc


def load_env(path: Path) -> dict[str, str]:
    """Load local .env values without writing secret values into artifacts."""
    loaded: dict[str, str] = {}
    if not path.exists():
        return loaded
    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            raise PipelineError(f"Invalid .env line {line_number}: expected KEY=VALUE")
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)
        loaded[key] = value
    return loaded


def save_stage_artifact(stage: str, payload: dict[str, Any]) -> None:
    """Record the state-machine contract and output summary for one stage."""
    if stage not in STAGES:
        raise PipelineError(f"Unknown stage: {stage}")
    STAGE_ARTIFACTS_DIR.mkdir(exist_ok=True)
    stage_index = STAGES.index(stage)
    artifact = {
        "stage": stage,
        "stage_index": stage_index,
        "timestamp": utc_now(),
        "contract": {
            "input": payload.get("input", {}),
            "output": payload.get("output", {}),
            "json_artifact": payload.get("json_artifact"),
            "citation_grounding": "Answers cite chunk IDs generated from disk-loaded documents.",
        },
        "data": payload.get("data", {}),
    }
    write_json(STAGE_ARTIFACTS_DIR / f"{stage_index:02d}_{stage.lower()}.json", artifact)


def clean_generated_artifacts() -> None:
    """Remove generated outputs so each run starts from fresh artifacts."""
    for name in REQUIRED_ROOT_ARTIFACTS + [
        "retrieval_metrics.json",
        "evaluation_metrics.json",
        "revised_answers.json",
        "retrieval_error_analysis.json",
    ]:
        path = ROOT / name
        if path.exists():
            path.unlink()


def normalize_policy(raw_policy: dict[str, Any]) -> dict[str, Any]:
    """Convert policy.json into the internal shape used by the pipeline."""
    retrieval = raw_policy.get("retrieval", {})
    answer_policy = raw_policy.get("answer_policy", {})
    allowed_labels = answer_policy.get("allowed_labels", ["supported", "insufficient_support", "not_in_corpus"])
    if not isinstance(allowed_labels, list) or not allowed_labels:
        raise PipelineError("policy.json answer_policy.allowed_labels must be a non-empty list")
    return {
        "retrieval": {
            "top_k": int(retrieval.get("top_k", 3)),
            "chunk_size_chars": int(retrieval.get("chunk_size_chars", 350)),
            "chunk_overlap_chars": int(retrieval.get("chunk_overlap_chars", 50)),
            "mode": retrieval.get("mode", "tfidf"),
        },
        "answer_policy": {
            "allowed_labels": allowed_labels,
            "require_citations": bool(answer_policy.get("require_citations", True)),
            "max_citations_per_answer": int(answer_policy.get("max_citations_per_answer", 3)),
            "forbidden_behaviours": answer_policy.get("forbidden_behaviours", []),
        },
    }


def normalize_queries(raw_queries: dict[str, Any]) -> list[dict[str, Any]]:
    """Read query records and preserve optional expected evidence labels."""
    queries = raw_queries.get("queries")
    if not isinstance(queries, list) or not queries:
        raise PipelineError("queries.json must contain a non-empty 'queries' list")
    normalized: list[dict[str, Any]] = []
    for index, item in enumerate(queries, start=1):
        if not isinstance(item, dict):
            raise PipelineError(f"Query #{index} must be an object")
        query_id = str(item.get("query_id") or item.get("id") or f"Q{index}").strip()
        question = str(item.get("question", "")).strip()
        if not query_id or not question:
            raise PipelineError(f"Query #{index} must include query_id and question")
        expected = item.get("expected_evidence") or item.get("expected_chunk_ids") or item.get("expected_documents")
        query = {"query_id": query_id, "question": question}
        if expected is not None:
            query["expected_evidence"] = expected
        normalized.append(query)
    return normalized


def read_documents(documents_dir: Path) -> list[dict[str, Any]]:
    """Read non-empty .txt files from the knowledge-base directory."""
    if not documents_dir.exists():
        raise PipelineError(f"documents/ directory is missing: {documents_dir}")
    documents = []
    for path in sorted(documents_dir.glob("*.txt")):
        text = path.read_text(encoding="utf-8").strip()
        if text:
            documents.append({"document_name": path.name, "path": path, "text": text})
    if not documents:
        raise PipelineError("documents/ contains no non-empty .txt files")
    return documents


def deterministic_chunks(documents: list[dict[str, Any]], chunk_size: int, overlap: int) -> list[dict[str, Any]]:
    """Split documents into repeatable character chunks before retrieval."""
    if chunk_size <= 0:
        raise PipelineError("policy retrieval.chunk_size_chars must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise PipelineError("policy retrieval.chunk_overlap_chars must be >= 0 and smaller than chunk_size_chars")

    chunks = []
    for document in documents:
        text = document["text"]
        start = 0
        chunk_number = 1
        while start < len(text):
            end = min(start + chunk_size, len(text))
            if end < len(text):
                boundary = text.rfind(" ", start, end)
                min_width = max(start + 1, start + chunk_size // 2)
                if boundary >= min_width:
                    end = boundary
            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append(
                    {
                        "chunk_id": f"{Path(document['document_name']).stem}_chunk_{chunk_number}",
                        "document_name": document["document_name"],
                        "start_char": start,
                        "end_char": end,
                        "text": chunk_text,
                    }
                )
                chunk_number += 1
            if end >= len(text):
                break
            start = max(0, end - overlap)
    if not chunks:
        raise PipelineError("Document chunking produced no chunks")
    return chunks


def build_index(chunks: list[dict[str, Any]], mode: str) -> tuple[Any, Any, dict[str, Any]]:
    """Build the sklearn TF-IDF matrix and metadata used for retrieval."""
    texts = [chunk["text"] for chunk in chunks]
    if mode not in {"tfidf", "keyword"}:
        raise PipelineError("policy retrieval.mode must be 'tfidf' or 'keyword'")
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=1)
    matrix = vectorizer.fit_transform(texts)
    metadata = {
        "selected_mode": mode,
        "retrieval_modes_supported": ["tfidf", "keyword"],
        "chunk_count": len(chunks),
        "document_count": len({chunk["document_name"] for chunk in chunks}),
        "feature_count": int(matrix.shape[1]),
        "index_algorithm": "scikit-learn TfidfVectorizer",
        "built_at": utc_now(),
    }
    return vectorizer, matrix, metadata


def tokenize(text: str) -> list[str]:
    """Turn text into lowercase alphanumeric tokens."""
    return re.findall(r"[a-z0-9]+", text.lower())


def token_roots(text: str) -> set[str]:
    """Make simple token roots so local matching handles plurals and endings."""
    roots = set()
    for token in tokenize(text):
        root = token
        for suffix in ("ing", "ed", "ly", "s"):
            if len(root) > len(suffix) + 3 and root.endswith(suffix):
                root = root[: -len(suffix)]
                break
        roots.add(root)
    return roots


def keyword_score(question: str, chunk_text: str) -> float:
    """Score a chunk by simple token overlap with the question."""
    question_terms = Counter(tokenize(question))
    chunk_terms = Counter(tokenize(chunk_text))
    if not question_terms:
        return 0.0
    overlap = sum(min(count, chunk_terms[term]) for term, count in question_terms.items())
    return overlap / max(1, sum(question_terms.values()))


def retrieve_queries(
    queries: list[dict[str, Any]],
    chunks: list[dict[str, Any]],
    policy: dict[str, Any],
    vectorizer: Any,
    matrix: Any,
) -> list[dict[str, Any]]:
    """Retrieve top-k chunks for every query and keep ranks observable."""
    top_k = min(policy["retrieval"]["top_k"], len(chunks))
    mode = policy["retrieval"]["mode"]
    results = []
    if mode == "tfidf":
        query_matrix = vectorizer.transform([query["question"] for query in queries])
        scores = cosine_similarity(query_matrix, matrix)
    else:
        scores = np.array([[keyword_score(query["question"], chunk["text"]) for chunk in chunks] for query in queries])

    for query_index, query in enumerate(queries):
        ranked_indexes = np.argsort(scores[query_index])[::-1][:top_k]
        retrieved_chunks = []
        for rank, chunk_index in enumerate(ranked_indexes, start=1):
            chunk = chunks[int(chunk_index)]
            retrieved_chunks.append(
                {
                    "chunk_id": chunk["chunk_id"],
                    "document_name": chunk["document_name"],
                    "rank": rank,
                    "retrieval_score": round(float(scores[query_index][chunk_index]), 6),
                }
            )
        results.append(
            {
                "query_id": query["query_id"],
                "question": query["question"],
                "retrieved_chunks": retrieved_chunks,
            }
        )
    return results


def chunks_by_id(chunks: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Index chunk records by chunk_id for fast validation and lookup."""
    return {chunk["chunk_id"]: chunk for chunk in chunks}


def prompt_hash(prompt: str) -> str:
    """Hash prompts so LLM calls are traceable without storing full prompts."""
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def append_llm_call(
    stage: str,
    query_id: str | None,
    provider: str,
    model: str,
    prompt: str,
    input_artifacts: list[str],
    output_artifact: str,
) -> None:
    """Append one JSONL audit record for a generation or audit call."""
    record = {
        "stage": stage,
        "query_id": query_id,
        "timestamp": utc_now(),
        "provider": provider,
        "model": model,
        "prompt_hash": prompt_hash(prompt),
        "input_artifacts": input_artifacts,
        "output_artifact": output_artifact,
    }
    with LLM_CALLS_PATH.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")


def azure_client_from_env() -> Any:
    """Create the Azure OpenAI or Foundry v1 client from environment values."""
    endpoint = os.environ.get("AZURE_OPENAI_ENDPOINT", "").strip()
    api_key = os.environ.get("AZURE_OPENAI_API_KEY", "").strip()
    api_version = os.environ.get("AZURE_OPENAI_API_VERSION", "").strip()
    if not endpoint or not api_key:
        raise PipelineError("Azure generation requires AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_API_KEY")
    try:
        from openai import AzureOpenAI, OpenAI
    except ImportError as exc:
        raise PipelineError("The openai package is required for Azure generation") from exc
    if endpoint.rstrip("/").endswith("/openai/v1") and not api_version:
        return OpenAI(base_url=endpoint.rstrip("/"), api_key=api_key)
    if not api_version:
        raise PipelineError("AZURE_OPENAI_API_VERSION is required unless AZURE_OPENAI_ENDPOINT ends with /openai/v1")
    return AzureOpenAI(azure_endpoint=endpoint, api_key=api_key, api_version=api_version)


def call_azure_responses(client: Any, model: str, prompt: str) -> str:
    """Call the Azure/OpenAI Responses API and return model text."""
    response = client.responses.create(
        model=model,
        input=[
            {
                "role": "system",
                "content": "You produce strict JSON for a staged RAG pipeline and never use outside knowledge.",
            },
            {"role": "user", "content": prompt},
        ],
    )
    return response.output_text.strip()


def extract_json_object(text: str) -> dict[str, Any]:
    """Parse strict JSON from an LLM response, including fenced JSON blocks."""
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?", "", stripped).strip()
        stripped = re.sub(r"```$", "", stripped).strip()
    try:
        return json.loads(stripped)
    except json.JSONDecodeError as exc:
        raise PipelineError(f"LLM returned invalid JSON: {exc}; output={text[:300]!r}") from exc


def relevant_evidence(question: str, final_chunks: list[dict[str, Any]]) -> list[tuple[str, str]]:
    """Find local evidence sentences that overlap with the question."""
    question_terms = token_roots(question) - {
        "a",
        "an",
        "can",
        "customer",
        "does",
        "for",
        "get",
        "how",
        "in",
        "is",
        "the",
        "what",
    }
    candidates = []
    for chunk in final_chunks:
        for sentence in re.split(r"(?<=[.!?])\s+", chunk["text"]):
            sentence_terms = token_roots(sentence)
            score = len(question_terms & sentence_terms)
            if score:
                candidates.append((score, chunk["chunk_id"], sentence.strip()))
    candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
    return [(chunk_id, sentence) for _, chunk_id, sentence in candidates]


def relevant_sentences(question: str, final_chunks: list[dict[str, Any]]) -> list[str]:
    """Return only the evidence sentence text for simple revised answers."""
    return [sentence for _, sentence in relevant_evidence(question, final_chunks)]


def local_draft_answer(
    query: dict[str, Any],
    retrieved: list[dict[str, Any]],
    chunk_lookup: dict[str, dict[str, Any]],
    policy: dict[str, Any],
) -> dict[str, Any]:
    """Create a deterministic draft answer when external LLM calls are off."""
    max_citations = policy["answer_policy"]["max_citations_per_answer"]
    positive = [item for item in retrieved if item["retrieval_score"] > 0]
    candidate_ids = [item["chunk_id"] for item in positive[:max_citations]]
    if not candidate_ids and retrieved:
        candidate_ids = [retrieved[0]["chunk_id"]]
    final_chunks = [chunk_lookup[chunk_id] for chunk_id in candidate_ids]
    evidence = relevant_evidence(query["question"], final_chunks)
    if positive and evidence:
        label = "supported"
        citation_ids = [evidence[0][0]]
        answer = evidence[0][1]
        reasoning = "The answer is drawn from retrieved chunks with non-zero retrieval scores."
    elif retrieved:
        label = "insufficient_support"
        citation_ids = candidate_ids[:1]
        answer = "The retrieved context is weak for this question, so the answer should be treated as insufficiently supported."
        reasoning = "Retrieval returned chunks, but matching evidence was weak or indirect."
    else:
        label = "not_in_corpus"
        citation_ids = []
        answer = "The corpus does not provide enough evidence to answer this question."
        reasoning = "No retrieved context was available."
    return {
        "query_id": query["query_id"],
        "answer": answer,
        "label": label,
        "citations": citation_ids,
        "reasoning_summary": reasoning,
    }


def draft_prompt(query: dict[str, Any], retrieved_chunks: list[dict[str, Any]], policy: dict[str, Any]) -> str:
    """Build the Stage 1 prompt with question, retrieved chunks, and policy."""
    return json.dumps(
        {
            "task": "Generate one grounded draft answer as JSON.",
            "required_schema": {
                "query_id": "string",
                "answer": "string",
                "label": policy["answer_policy"]["allowed_labels"],
                "citations": ["chunk_id"],
                "reasoning_summary": "string",
            },
            "query": query,
            "retrieved_chunks": retrieved_chunks,
            "answer_policy": policy["answer_policy"],
        },
        indent=2,
        sort_keys=True,
    )


def generate_draft_answers(
    queries: list[dict[str, Any]],
    retrieval_results: list[dict[str, Any]],
    chunks: list[dict[str, Any]],
    policy: dict[str, Any],
    llm_mode: str,
) -> list[dict[str, Any]]:
    """Generate one draft answer per query after retrieval is complete."""
    lookup = chunks_by_id(chunks)
    retrieval_by_query = {item["query_id"]: item for item in retrieval_results}
    provider = "local_stub"
    model = "deterministic-extractive"
    client = None
    if llm_mode == "azure":
        client = azure_client_from_env()
        provider = "azure_openai_foundry"
        model = os.environ.get("AZURE_OPENAI_DEPLOYMENT", "").strip()
        if not model:
            raise PipelineError("AZURE_OPENAI_DEPLOYMENT is required for Azure generation")

    drafts = []
    for query in queries:
        retrieved = retrieval_by_query[query["query_id"]]["retrieved_chunks"]
        retrieved_with_text = [{**item, "text": lookup[item["chunk_id"]]["text"]} for item in retrieved]
        prompt = draft_prompt(query, retrieved_with_text, policy)
        if client is None:
            draft = local_draft_answer(query, retrieved, lookup, policy)
        else:
            draft = extract_json_object(call_azure_responses(client, model, prompt))
        append_llm_call(
            "DRAFT_ANSWERS_GENERATED",
            query["query_id"],
            provider,
            model,
            prompt,
            ["queries.json", "policy.json", "retrieval_results.json", "chunks.json"],
            "draft_answers.json",
        )
        drafts.append(normalize_draft(draft, query, retrieved, policy))
    return drafts


def normalize_draft(
    draft: dict[str, Any],
    query: dict[str, Any],
    retrieved: list[dict[str, Any]],
    policy: dict[str, Any],
) -> dict[str, Any]:
    """Force draft answers into the required schema and citation rules."""
    allowed = set(policy["answer_policy"]["allowed_labels"])
    retrieved_ids = {item["chunk_id"] for item in retrieved}
    label = draft.get("label")
    if label not in allowed:
        label = "insufficient_support" if "insufficient_support" in allowed else sorted(allowed)[0]
    citations = [chunk_id for chunk_id in draft.get("citations", []) if chunk_id in retrieved_ids]
    if policy["answer_policy"]["require_citations"] and not citations and retrieved:
        citations = [retrieved[0]["chunk_id"]]
        if label == "supported":
            label = "insufficient_support" if "insufficient_support" in allowed else label
    return {
        "query_id": query["query_id"],
        "answer": str(draft.get("answer", "")).strip() or "The retrieved context is insufficient to answer this question.",
        "label": label,
        "citations": citations[: policy["answer_policy"]["max_citations_per_answer"]],
        "reasoning_summary": str(draft.get("reasoning_summary", "")).strip()
        or "Generated from the retrieved context for this query.",
    }


def display_review(retrieval_results: list[dict[str, Any]], drafts: list[dict[str, Any]]) -> None:
    """Show retrieved chunks and draft labels for the human checkpoint."""
    labels = {draft["query_id"]: draft["label"] for draft in drafts}
    print("\nHuman review checkpoint")
    for result in retrieval_results:
        chunk_ids = ", ".join(item["chunk_id"] for item in result["retrieved_chunks"])
        print(f"{result['query_id']}: {result['question']}")
        print(f"  retrieved: {chunk_ids}")
        print(f"  draft label: {labels.get(result['query_id'])}")


def parse_override_lines(lines: list[str], chunk_lookup: dict[str, dict[str, Any]]) -> dict[str, list[str]]:
    """Parse human override lines and reject unknown chunk IDs."""
    overrides: dict[str, list[str]] = {}
    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue
        if ":" in line:
            query_id, chunk_part = line.split(":", 1)
        else:
            pieces = line.split(maxsplit=1)
            if len(pieces) != 2:
                raise PipelineError("Override must be '<query_id>: chunk_id,chunk_id' or '<query_id> chunk_id,chunk_id'")
            query_id, chunk_part = pieces
        chunk_ids = [chunk_id.strip() for chunk_id in chunk_part.split(",") if chunk_id.strip()]
        missing = [chunk_id for chunk_id in chunk_ids if chunk_id not in chunk_lookup]
        if missing:
            raise PipelineError(f"Override for {query_id.strip()} references unknown chunk ids: {', '.join(missing)}")
        overrides[query_id.strip()] = chunk_ids
    return overrides


def human_review_checkpoint(
    retrieval_results: list[dict[str, Any]],
    drafts: list[dict[str, Any]],
    chunks: list[dict[str, Any]],
    interactive: bool,
    override_file: Path | None,
) -> dict[str, Any]:
    """Let a reviewer replace retrieved chunks before the audit stage."""
    chunk_lookup = chunks_by_id(chunks)
    display_review(retrieval_results, drafts)
    lines: list[str] = []
    if override_file:
        lines = override_file.read_text(encoding="utf-8").splitlines()
    elif interactive and sys.stdin.isatty():
        print(
            "Do you want to override retrieved chunks for any query before audit?\n"
            "Enter query_id and comma-separated chunk_ids to force as final context, or press Enter to continue."
        )
        first = input("> ").strip()
        if first:
            lines.append(first)
            print("Enter another override or press Enter to continue.")
            while True:
                next_line = input("> ").strip()
                if not next_line:
                    break
                lines.append(next_line)
    overrides = parse_override_lines(lines, chunk_lookup)
    reviewed = []
    retrieval_by_query = {item["query_id"]: item for item in retrieval_results}
    for query_id, result in retrieval_by_query.items():
        original_ids = [item["chunk_id"] for item in result["retrieved_chunks"]]
        final_ids = overrides.get(query_id, original_ids)
        reviewed.append(
            {
                "query_id": query_id,
                "override_applied": query_id in overrides,
                "original_retrieved_chunk_ids": original_ids,
                "final_context_chunk_ids": final_ids,
            }
        )
    artifact = {"overrides": [{"query_id": key, "forced_chunk_ids": value} for key, value in sorted(overrides.items())], "reviewed_contexts": reviewed}
    write_json(ROOT / "review_overrides.json", artifact)
    return artifact


def audit_prompt(
    query: dict[str, Any],
    draft: dict[str, Any],
    final_chunks: list[dict[str, Any]],
    policy: dict[str, Any],
) -> str:
    """Build the Stage 2 prompt using the final reviewed context."""
    return json.dumps(
        {
            "task": "Audit one draft answer against final context and return strict JSON.",
            "required_schema": {
                "query_id": "string",
                "audit_label": "pass | fail",
                "support_assessment": "string",
                "citation_check": "string",
                "hallucination_risk": "low | medium | high",
                "recommended_fix": "string",
            },
            "question": query["question"],
            "draft_answer": draft,
            "final_context": final_chunks,
            "answer_policy": policy["answer_policy"],
            "forbidden_behaviours": policy["answer_policy"]["forbidden_behaviours"],
        },
        indent=2,
        sort_keys=True,
    )


def local_audit(
    query: dict[str, Any],
    draft: dict[str, Any],
    final_chunks: list[dict[str, Any]],
    policy: dict[str, Any],
) -> dict[str, Any]:
    """Run a deterministic audit when external LLM audit calls are off."""
    final_ids = {chunk["chunk_id"] for chunk in final_chunks}
    citations = set(draft.get("citations", []))
    citations_in_context = citations <= final_ids and bool(citations)
    context_text = " ".join(chunk["text"].lower() for chunk in final_chunks)
    answer_terms = set(tokenize(draft.get("answer", ""))) - {"the", "is", "a", "an", "and", "or", "to", "for", "in"}
    supported_terms = sum(1 for term in answer_terms if term in context_text)
    support_ratio = supported_terms / max(1, len(answer_terms))
    if draft["label"] == "supported" and citations_in_context and support_ratio >= 0.35:
        audit_label = "pass"
        risk = "low"
        fix = "No change recommended."
        support = "The answer is supported by cited chunks in the final context."
    elif draft["label"] == "not_in_corpus":
        audit_label = "pass"
        risk = "low"
        fix = "No change recommended."
        support = "The answer is conservative and does not overclaim corpus support."
    else:
        audit_label = "fail"
        risk = "high" if not citations_in_context else "medium"
        fix = "Revise the answer to state only what the final context directly supports."
        support = "The answer has weak support or citation/context mismatch."
    return {
        "query_id": query["query_id"],
        "audit_label": audit_label,
        "support_assessment": support,
        "citation_check": "citations match final context" if citations_in_context else "citations are missing or outside final context",
        "hallucination_risk": risk,
        "recommended_fix": fix,
    }


def run_answer_audit(
    queries: list[dict[str, Any]],
    drafts: list[dict[str, Any]],
    review: dict[str, Any],
    chunks: list[dict[str, Any]],
    policy: dict[str, Any],
    llm_mode: str,
) -> list[dict[str, Any]]:
    """Audit each query separately after human review is complete."""
    lookup = chunks_by_id(chunks)
    query_by_id = {query["query_id"]: query for query in queries}
    draft_by_id = {draft["query_id"]: draft for draft in drafts}
    final_ids_by_query = {item["query_id"]: item["final_context_chunk_ids"] for item in review["reviewed_contexts"]}
    provider = "local_stub"
    model = "deterministic-audit"
    client = None
    if llm_mode == "azure":
        client = azure_client_from_env()
        provider = "azure_openai_foundry"
        model = os.environ.get("AZURE_OPENAI_DEPLOYMENT", "").strip()
    audits = []
    for query_id, final_ids in final_ids_by_query.items():
        query = query_by_id[query_id]
        draft = draft_by_id[query_id]
        final_chunks = [lookup[chunk_id] for chunk_id in final_ids]
        prompt = audit_prompt(query, draft, final_chunks, policy)
        if client is None:
            audit = local_audit(query, draft, final_chunks, policy)
        else:
            audit = extract_json_object(call_azure_responses(client, model, prompt))
        append_llm_call(
            "ANSWERS_AUDITED",
            query_id,
            provider,
            model,
            prompt,
            ["queries.json", "policy.json", "draft_answers.json", "review_overrides.json", "chunks.json"],
            "answer_audit.json",
        )
        audits.append(normalize_audit(audit, query_id))
    return audits


def normalize_audit(audit: dict[str, Any], query_id: str) -> dict[str, Any]:
    """Force audit output into the required schema and allowed values."""
    audit_label = audit.get("audit_label") if audit.get("audit_label") in {"pass", "fail"} else "fail"
    risk = audit.get("hallucination_risk") if audit.get("hallucination_risk") in {"low", "medium", "high"} else "high"
    return {
        "query_id": query_id,
        "audit_label": audit_label,
        "support_assessment": str(audit.get("support_assessment", "")).strip() or "No support assessment provided.",
        "citation_check": str(audit.get("citation_check", "")).strip() or "No citation check provided.",
        "hallucination_risk": risk,
        "recommended_fix": str(audit.get("recommended_fix", "")).strip() or "Review and revise conservatively.",
    }


def generate_revised_answers(
    queries: list[dict[str, Any]],
    drafts: list[dict[str, Any]],
    audits: list[dict[str, Any]],
    review: dict[str, Any],
    chunks: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Create conservative revised answers for failed or high-risk audits."""
    lookup = chunks_by_id(chunks)
    query_by_id = {query["query_id"]: query for query in queries}
    draft_by_id = {draft["query_id"]: draft for draft in drafts}
    final_ids_by_query = {item["query_id"]: item["final_context_chunk_ids"] for item in review["reviewed_contexts"]}
    revised = []
    for audit in audits:
        if audit["audit_label"] != "fail" and audit["hallucination_risk"] != "high":
            continue
        query = query_by_id[audit["query_id"]]
        final_ids = final_ids_by_query[audit["query_id"]]
        final_chunks = [lookup[chunk_id] for chunk_id in final_ids]
        sentences = relevant_sentences(query["question"], final_chunks)
        answer = " ".join(sentences[:1]) if sentences else "The final context is insufficient to answer this question."
        revised_answer = {
            "query_id": audit["query_id"],
            "answer": answer,
            "label": "supported" if sentences else "insufficient_support",
            "citations": final_ids[:1] if final_ids else [],
            "reasoning_summary": "Revised after audit to use only final reviewed context.",
            "replaces_answer": draft_by_id[audit["query_id"]]["answer"],
        }
        prompt = json.dumps({"task": "Revised conservative answer", "query": query, "final_context_ids": final_ids}, sort_keys=True)
        append_llm_call(
            "REVISED_ANSWERS_GENERATED",
            audit["query_id"],
            "local_stub",
            "deterministic-revision",
            prompt,
            ["answer_audit.json", "review_overrides.json", "chunks.json"],
            "revised_answers.json",
        )
        revised.append(revised_answer)
    return revised


def retrieval_metrics(queries: list[dict[str, Any]], retrieval_results: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Compute recall@k and hit@k when expected evidence is available."""
    annotated = [query for query in queries if "expected_evidence" in query]
    if not annotated:
        return None
    retrieval_by_id = {result["query_id"]: result for result in retrieval_results}
    per_query = []
    hits = 0
    recalls = []
    for query in annotated:
        expected = query["expected_evidence"]
        if isinstance(expected, str):
            expected_set = {expected}
        else:
            expected_set = set(expected)
        retrieved_ids = {item["chunk_id"] for item in retrieval_by_id[query["query_id"]]["retrieved_chunks"]}
        retrieved_docs = {item["document_name"] for item in retrieval_by_id[query["query_id"]]["retrieved_chunks"]}
        matched = expected_set & (retrieved_ids | retrieved_docs)
        hit = bool(matched)
        recall = len(matched) / max(1, len(expected_set))
        hits += int(hit)
        recalls.append(recall)
        per_query.append(
            {
                "query_id": query["query_id"],
                "hit_at_k": hit,
                "recall_at_k": recall,
                "expected_evidence": sorted(expected_set),
                "matched_evidence": sorted(matched),
            }
        )
    return {
        "evaluated_queries": len(annotated),
        "hit_at_k": hits / len(annotated),
        "recall_at_k": sum(recalls) / len(recalls),
        "per_query": per_query,
    }


def validation_check_summary(validation: dict[str, Any]) -> dict[str, Any]:
    """Summarize validation errors into named pass/fail checks."""
    checks = [
        {
            "name": "required artifacts exist",
            "passed": not any(error.startswith("Missing required artifact") for error in validation["errors"]),
        },
        {
            "name": "every query has retrieval results",
            "passed": not any("missing retrieval result" in error for error in validation["errors"]),
        },
        {
            "name": "draft labels are allowed",
            "passed": not any("draft label not allowed" in error for error in validation["errors"]),
        },
        {
            "name": "draft citations reference retrieved chunks",
            "passed": not any("draft citations not in retrieved chunks" in error for error in validation["errors"]),
        },
        {
            "name": "one draft LLM call record per query",
            "passed": not any("draft LLM call record" in error for error in validation["errors"]),
        },
        {
            "name": "one audit LLM call record per query",
            "passed": not any("audit LLM call record" in error for error in validation["errors"]),
        },
        {
            "name": "one audit result per query",
            "passed": not any("one audit per query" in error for error in validation["errors"]),
        },
    ]
    passed = sum(1 for check in checks if check["passed"])
    return {"passed": passed, "failed": len(checks) - passed, "total": len(checks), "checks": checks}


def evaluation_metrics(
    queries: list[dict[str, Any]],
    retrieval_results: list[dict[str, Any]],
    drafts: list[dict[str, Any]],
    audits: list[dict[str, Any]],
    review: dict[str, Any],
    retrieval_metric_result: dict[str, Any] | None,
    validation: dict[str, Any],
) -> dict[str, Any]:
    """Compute run-level quality metrics used in reports and README results."""
    query_count = len(queries)
    final_context_by_query = {item["query_id"]: set(item["final_context_chunk_ids"]) for item in review["reviewed_contexts"]}
    retrieved_by_query = {
        item["query_id"]: {chunk["chunk_id"] for chunk in item["retrieved_chunks"]}
        for item in retrieval_results
    }
    supported_count = sum(1 for draft in drafts if draft["label"] == "supported")
    audit_pass_count = sum(1 for audit in audits if audit["audit_label"] == "pass")
    grounded_count = 0
    grounding_details = []
    audit_by_query = {audit["query_id"]: audit for audit in audits}
    for draft in drafts:
        query_id = draft["query_id"]
        citations = set(draft["citations"])
        citation_ok = bool(citations) and citations <= retrieved_by_query.get(query_id, set())
        final_context_ok = citations <= final_context_by_query.get(query_id, set())
        audit_ok = audit_by_query[query_id]["audit_label"] == "pass"
        grounded = citation_ok and final_context_ok and audit_ok
        grounded_count += int(grounded)
        grounding_details.append(
            {
                "query_id": query_id,
                "grounded": grounded,
                "citations": sorted(citations),
                "citation_ids_in_retrieval": citation_ok,
                "citation_ids_in_final_context": final_context_ok,
                "audit_passed": audit_ok,
            }
        )
    return {
        "total_queries": query_count,
        "retrieval_recall_at_k": None if retrieval_metric_result is None else retrieval_metric_result["recall_at_k"],
        "retrieval_hit_at_k": None if retrieval_metric_result is None else retrieval_metric_result["hit_at_k"],
        "supported_answers": supported_count,
        "supported_rate": supported_count / max(1, query_count),
        "audit_passed": audit_pass_count,
        "audit_pass_rate": audit_pass_count / max(1, query_count),
        "grounding_verified": grounded_count,
        "grounding_verification_rate": grounded_count / max(1, query_count),
        "validation_pass_rate": 1.0 if validation["valid"] else 0.0,
        "validation_checks": validation_check_summary(validation),
        "per_query_grounding": grounding_details,
    }


def retrieval_error_analysis(
    retrieval_results: list[dict[str, Any]],
    audits: list[dict[str, Any]],
    review: dict[str, Any],
) -> list[dict[str, str]]:
    """Classify observable retrieval issues from scores, overrides, and audits."""
    audit_by_id = {audit["query_id"]: audit for audit in audits}
    review_by_id = {item["query_id"]: item for item in review["reviewed_contexts"]}
    analysis = []
    for result in retrieval_results:
        query_id = result["query_id"]
        top_score = result["retrieved_chunks"][0]["retrieval_score"] if result["retrieved_chunks"] else 0.0
        audit = audit_by_id[query_id]
        reviewed = review_by_id[query_id]
        if reviewed["override_applied"]:
            failure_type = "ranking"
            description = "Human review replaced the original retrieval context before audit."
        elif top_score == 0:
            failure_type = "corpus_gap"
            description = "Top retrieval score was zero, indicating no lexical evidence match."
        elif audit["audit_label"] == "fail":
            failure_type = "ambiguity"
            description = "Retrieval returned evidence, but audit found answer support problems."
        else:
            failure_type = "none"
            description = "No retrieval failure observed from available artifacts."
        analysis.append({"query_id": query_id, "failure_type": failure_type, "description": description})
    return analysis


def write_final_report(
    queries: list[dict[str, Any]],
    drafts: list[dict[str, Any]],
    audits: list[dict[str, Any]],
    review: dict[str, Any],
    revised: list[dict[str, Any]],
    error_analysis: list[dict[str, str]],
) -> None:
    """Write the final human-readable evaluation report after audit."""
    draft_by_id = {draft["query_id"]: draft for draft in drafts}
    audit_by_id = {audit["query_id"]: audit for audit in audits}
    revised_by_id = {answer["query_id"]: answer for answer in revised}
    review_by_id = {item["query_id"]: item for item in review["reviewed_contexts"]}
    lines = [
        "# Final Evaluation Report",
        "",
        "## Retrieval Summary",
        f"- Queries evaluated: {len(queries)}",
        f"- Overrides applied: {sum(1 for item in review['reviewed_contexts'] if item['override_applied'])}",
        "",
        "## Query-by-Query Results",
    ]
    for query in queries:
        query_id = query["query_id"]
        draft = draft_by_id[query_id]
        audit = audit_by_id[query_id]
        reviewed = review_by_id[query_id]
        recommendation = revised_by_id.get(query_id, {}).get("answer") or audit["recommended_fix"]
        lines.extend(
            [
                f"### {query_id}",
                f"- Question: {query['question']}",
                f"- Final context chunk IDs: {', '.join(reviewed['final_context_chunk_ids'])}",
                f"- Draft label: {draft['label']}",
                f"- Audit label: {audit['audit_label']}",
                f"- Final recommendation: {recommendation}",
                "",
            ]
        )
    lines.extend(["## Reviewed Overrides"])
    if review["overrides"]:
        for override in review["overrides"]:
            lines.append(f"- {override['query_id']}: {', '.join(override['forced_chunk_ids'])}")
    else:
        lines.append("- No overrides were applied.")
    lines.extend(["", "## Audit Findings"])
    for audit in audits:
        lines.append(f"- {audit['query_id']}: {audit['audit_label']}, risk={audit['hallucination_risk']}. {audit['support_assessment']}")
    lines.extend(["", "## Failure Modes Observed"])
    for item in error_analysis:
        lines.append(f"- {item['query_id']}: {item['failure_type']} - {item['description']}")
    lines.extend(
        [
            "",
            "## Recommended Improvements",
            "- Add expected evidence annotations to queries for stronger retrieval metrics.",
            "- Use manual review notes in production instead of accepting the default checkpoint.",
            "- Expand the corpus or chunking policy when audits identify corpus gaps.",
            "",
        ]
    )
    (ROOT / "final_report.md").write_text("\n".join(lines), encoding="utf-8")


def validate_artifacts(policy: dict[str, Any], queries: list[dict[str, Any]]) -> dict[str, Any]:
    """Run lightweight in-pipeline validation before finalising results."""
    errors = []
    for name in REQUIRED_ROOT_ARTIFACTS:
        if not (ROOT / name).exists():
            errors.append(f"Missing required artifact: {name}")
    allowed = set(policy["answer_policy"]["allowed_labels"])
    retrieval = load_json(ROOT / "retrieval_results.json") if (ROOT / "retrieval_results.json").exists() else []
    drafts = load_json(ROOT / "draft_answers.json") if (ROOT / "draft_answers.json").exists() else []
    audits = load_json(ROOT / "answer_audit.json") if (ROOT / "answer_audit.json").exists() else []
    retrieved_by_query = {item["query_id"]: {chunk["chunk_id"] for chunk in item["retrieved_chunks"]} for item in retrieval}
    for query in queries:
        if query["query_id"] not in retrieved_by_query:
            errors.append(f"{query['query_id']}: missing retrieval result")
    for draft in drafts:
        if draft.get("label") not in allowed:
            errors.append(f"{draft.get('query_id')}: draft label not allowed")
        bad_citations = set(draft.get("citations", [])) - retrieved_by_query.get(draft.get("query_id"), set())
        if bad_citations:
            errors.append(f"{draft.get('query_id')}: draft citations not in retrieved chunks: {sorted(bad_citations)}")
    call_records = read_llm_calls()
    for query in queries:
        draft_calls = [call for call in call_records if call["stage"] == "DRAFT_ANSWERS_GENERATED" and call["query_id"] == query["query_id"]]
        audit_calls = [call for call in call_records if call["stage"] == "ANSWERS_AUDITED" and call["query_id"] == query["query_id"]]
        if len(draft_calls) != 1:
            errors.append(f"{query['query_id']}: expected exactly one draft LLM call record")
        if len(audit_calls) != 1:
            errors.append(f"{query['query_id']}: expected exactly one audit LLM call record")
    if len(audits) != len(queries):
        errors.append("answer_audit.json must contain one audit per query")
    return {"valid": not errors, "errors": errors}


def read_llm_calls() -> list[dict[str, Any]]:
    """Read the JSONL LLM call log for validation checks."""
    if not LLM_CALLS_PATH.exists():
        return []
    calls = []
    for line_number, line in enumerate(LLM_CALLS_PATH.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            calls.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise PipelineError(f"Invalid JSONL record in llm_calls.jsonl line {line_number}: {exc}") from exc
    return calls


def run_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    """Execute the full staged RAG pipeline from disk inputs to final report."""
    load_env(ROOT / ".env")
    clean_generated_artifacts()
    save_stage_artifact("INIT", {"input": {"argv": vars(args)}, "output": {"stage_count": len(STAGES)}, "json_artifact": None})

    raw_queries = load_json(QUERIES_PATH)
    raw_policy = load_json(POLICY_PATH)
    documents = read_documents(DOCUMENTS_DIR)
    queries = normalize_queries(raw_queries)
    policy = normalize_policy(raw_policy)
    save_stage_artifact(
        "INPUTS_LOADED",
        {
            "input": {"documents": "documents/*.txt", "queries": "queries.json", "policy": "policy.json"},
            "output": {"documents": len(documents), "queries": len(queries)},
            "json_artifact": None,
        },
    )

    chunks = deterministic_chunks(
        documents,
        policy["retrieval"]["chunk_size_chars"],
        policy["retrieval"]["chunk_overlap_chars"],
    )
    write_json(ROOT / "chunks.json", chunks)
    save_stage_artifact("DOCUMENTS_CHUNKED", {"input": {"documents": len(documents)}, "output": {"chunks": len(chunks)}, "json_artifact": "chunks.json"})

    vectorizer, matrix, metadata = build_index(chunks, policy["retrieval"]["mode"])
    write_json(ROOT / "index_metadata.json", metadata)
    save_stage_artifact("INDEX_BUILT", {"input": {"chunks": len(chunks)}, "output": metadata, "json_artifact": "index_metadata.json"})

    retrieval_results = retrieve_queries(queries, chunks, policy, vectorizer, matrix)
    write_json(ROOT / "retrieval_results.json", retrieval_results)
    save_stage_artifact(
        "RETRIEVAL_COMPLETE",
        {"input": {"queries": len(queries), "top_k": policy["retrieval"]["top_k"]}, "output": {"results": len(retrieval_results)}, "json_artifact": "retrieval_results.json"},
    )

    drafts = generate_draft_answers(queries, retrieval_results, chunks, policy, args.llm_mode)
    write_json(ROOT / "draft_answers.json", drafts)
    save_stage_artifact("DRAFT_ANSWERS_GENERATED", {"input": {"retrieval_results": len(retrieval_results)}, "output": {"drafts": len(drafts)}, "json_artifact": "draft_answers.json"})

    review = human_review_checkpoint(retrieval_results, drafts, chunks, args.interactive_review, Path(args.override_file) if args.override_file else None)
    save_stage_artifact("HUMAN_REVIEW_COMPLETE", {"input": {"drafts": len(drafts)}, "output": {"overrides": len(review["overrides"])}, "json_artifact": "review_overrides.json"})

    audits = run_answer_audit(queries, drafts, review, chunks, policy, args.llm_mode)
    write_json(ROOT / "answer_audit.json", audits)
    save_stage_artifact("ANSWERS_AUDITED", {"input": {"review": "review_overrides.json"}, "output": {"audits": len(audits)}, "json_artifact": "answer_audit.json"})

    metrics = retrieval_metrics(queries, retrieval_results)
    if metrics is not None:
        write_json(ROOT / "retrieval_metrics.json", metrics)

    revised = generate_revised_answers(queries, drafts, audits, review, chunks)
    write_json(ROOT / "revised_answers.json", revised)

    error_analysis = retrieval_error_analysis(retrieval_results, audits, review)
    write_json(ROOT / "retrieval_error_analysis.json", error_analysis)

    write_final_report(queries, drafts, audits, review, revised, error_analysis)
    save_stage_artifact("FINAL_REPORT_GENERATED", {"input": {"audits": len(audits)}, "output": {"path": "final_report.md"}, "json_artifact": "final_report.md"})

    validation = validate_artifacts(policy, queries)
    save_stage_artifact("VALIDATION_COMPLETE", {"input": {"artifacts": REQUIRED_ROOT_ARTIFACTS}, "output": validation, "json_artifact": None})
    eval_metrics = evaluation_metrics(queries, retrieval_results, drafts, audits, review, metrics, validation)
    write_json(ROOT / "evaluation_metrics.json", eval_metrics)
    if not validation["valid"]:
        raise PipelineError("Validation failed: " + "; ".join(validation["errors"]))

    final = {
        "status": "complete",
        "queries": len(queries),
        "chunks": len(chunks),
        "llm_mode": args.llm_mode,
        "evaluation_metrics": "evaluation_metrics.json",
        "required_artifacts": REQUIRED_ROOT_ARTIFACTS,
    }
    save_stage_artifact("RESULTS_FINALISED", {"input": {"validation": validation}, "output": final, "json_artifact": None})
    return final


def parse_args(argv: list[str]) -> argparse.Namespace:
    """Parse command-line options for local, Azure, and review modes."""
    parser = argparse.ArgumentParser(description="Replayable mini RAG pipeline.")
    parser.add_argument("--llm-mode", choices=["local", "azure"], default="local")
    parser.add_argument("--interactive-review", action="store_true", help="Pause for terminal retrieval overrides.")
    parser.add_argument("--override-file", help="Optional file with overrides, one '<query_id>: chunk_id,chunk_id' per line.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Command-line entrypoint that reports pipeline errors clearly."""
    try:
        result = run_pipeline(parse_args(argv or sys.argv[1:]))
    except PipelineError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
