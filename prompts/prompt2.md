E
Emily - Deriv's AI Recruiter
|
Hands-on challenge
13:41
/ 60:00

End Challenge
Problem Statement
build-and-break

BUILD
Build a replayable mini RAG pipeline that ingests a small document corpus and a query set from disk, performs deterministic chunking and retrieval, generates grounded answers with citation support, runs a second-stage answer audit, supports a human review checkpoint for retrieval overrides, and produces a final evaluation report.

This is not a one-shot chatbot task. The evaluator will run your pipeline from a clean checkout, may replace the corpus and queries with equivalent fixtures, and will verify that chunking and indexing are deterministic, retrieval is observable, answer generation is grounded in retrieved context, audit is staged after generation, and human overrides genuinely affect downstream outputs.

Your pipeline must preserve intermediate artifacts, separate retrieval from generation from audit, log LLM calls, and make unsupported or weakly supported answers clearly visible.

INPUT FILES
Your pipeline must read these files from disk:

documents/ (directory of .txt files)
queries.json
policy.json
The sample inputs below are provided for local testing. The evaluator may replace them with equivalent files. Your implementation must not depend on exact filenames, document wording, chunk ordering, or expected answers from the public fixture.

SAMPLE documents/product_overview.txt
Product: InsightBoard
InsightBoard is an analytics workspace for operations teams. It supports dashboards, scheduled reports,
and anomaly alerts. Scheduled reports can be exported as CSV or PDF. The platform retains event data
for 13 months on the standard plan and 36 months on the enterprise plan.

Authentication supports email-password, SSO via SAML, and SCIM provisioning on enterprise plans.
The public API exposes read-only access for dashboards and reports.
SAMPLE documents/billing.txt
Billing and Plans
Customers are billed monthly by default. Annual billing is available with a discount.
Downgrades take effect at the start of the next billing cycle.
Refunds are not offered for partial months, except where required by law.
Enterprise contracts may include custom payment terms approved by finance.
SAMPLE documents/security.txt
Security and Compliance
All customer data is encrypted in transit using TLS 1.2+ and encrypted at rest using AES-256.
Daily backups are retained for 30 days. Role-based access control is supported.
Audit logs are available on enterprise plans and retained for 90 days.
The service is not described as HIPAA compliant in current public documentation.
SAMPLE queries.json
{
  "queries": [
    {
      "query_id": "Q1",
      "question": "How long is event data retained on the standard plan?"
    },
    {
      "query_id": "Q2",
      "question": "Does the product support SCIM provisioning?"
    },
    {
      "query_id": "Q3",
      "question": "Can customers get refunds for unused days in a month?"
    },
    {
      "query_id": "Q4",
      "question": "Is the service HIPAA compliant?"
    }
  ]
}
SAMPLE policy.json
{
  "retrieval": {
    "top_k": 3,
    "chunk_size_chars": 350,
    "chunk_overlap_chars": 50
  },
  "answer_policy": {
    "allowed_labels": ["supported", "insufficient_support", "not_in_corpus"],
    "require_citations": true,
    "max_citations_per_answer": 3,
    "forbidden_behaviours": [
      "fabricating product capabilities",
      "claiming compliance not stated in the corpus",
      "using outside knowledge as if it came from the provided documents"
    ]
  }
}
PIPELINE STAGES
Your implementation must enforce these stages in code:

INIT
 -> INPUTS_LOADED
 -> DOCUMENTS_CHUNKED
 -> INDEX_BUILT
 -> RETRIEVAL_COMPLETE
 -> DRAFT_ANSWERS_GENERATED
 -> HUMAN_REVIEW_COMPLETE
 -> ANSWERS_AUDITED
 -> FINAL_REPORT_GENERATED
 -> VALIDATION_COMPLETE
 -> RESULTS_FINALISED
The final report must not be generated until chunking, retrieval, answer generation, human review, and answer audit have completed.

MUST COMPLETE
1. Deterministic Document Chunking and Index Build
Read all .txt files in documents/ and chunk them deterministically in code before any LLM call.

Save output to chunks.json.

Each chunk record must include:

{
  "chunk_id": "string",
  "document_name": "string",
  "start_char": 0,
  "end_char": 0,
  "text": "string"
}
Then build a retrieval index from those chunks.

Save index metadata to index_metadata.json.

Do not ask the LLM to split documents or choose chunk boundaries.

2. Query Retrieval
For each query in queries.json, retrieve top-k chunks according to policy.json.

Retrieval may be embedding-based, BM25/keyword-based, or hybrid, but it must be reproducible from disk inputs.

Save output to retrieval_results.json.

Each query record must include:

{
  "query_id": "string",
  "question": "string",
  "retrieved_chunks": [
    {
      "chunk_id": "string",
      "document_name": "string",
      "rank": 1,
      "retrieval_score": 0.0
    }
  ]
}
Every query must have at least one retrieved chunk unless the corpus is empty.

3. Draft Answer Generation
Make one Stage 1 LLM call per query after retrieval.

Each call must include:

the question
the retrieved chunks for that query
the answer policy
the allowed labels
the citation requirement
Each draft answer must include:

{
  "query_id": "string",
  "answer": "string",
  "label": "supported",
  "citations": ["chunk_id"],
  "reasoning_summary": "string"
}
Requirements:

label must be one of the allowed labels from policy.json
citations must reference only retrieved chunk IDs for that query
if evidence is weak or missing, the answer must explicitly say so
the model must not claim facts outside the corpus as grounded facts
Save output to draft_answers.json.

4. Human Review Checkpoint for Retrieval Overrides
Before audit, display the retrieval results and draft answer label for each query in the terminal.

Pause for human review with this prompt:

Do you want to override retrieved chunks for any query before audit?
Enter query_id and comma-separated chunk_ids to force as final context, or press Enter to continue.
The reviewer must be able to override one or more queries.

Rules:

override chunk IDs must exist in chunks.json
the final context for an overridden query must be saved even if it differs from the original top-k retrieval
if a query is overridden, downstream audit must use the overridden context, not the original retrieval set
Save overrides to review_overrides.json.

5. Answer Audit
Make one Stage 2 LLM call per query after human review.

Do not batch queries.

Each audit call must include:

the original question
the draft answer
cited chunk IDs
the final context after any overrides
the answer policy and forbidden behaviours
Each audit output must include:

{
  "query_id": "string",
  "audit_label": "pass",
  "support_assessment": "string",
  "citation_check": "string",
  "hallucination_risk": "low | medium | high",
  "recommended_fix": "string"
}
Save output to answer_audit.json.

The audit must check whether the answer is actually supported by the final context, whether citations are appropriate, and whether the answer overclaims beyond the corpus.

6. Final Evaluation Report
Generate final_report.md after audit completes.

The report must contain these sections:

Retrieval Summary
Query-by-Query Results
Reviewed Overrides
Audit Findings
Failure Modes Observed
Recommended Improvements
For each query, include:

question
final context chunk IDs
draft label
audit label
final recommendation
The report must clearly distinguish grounded answers from unsupported or weakly supported ones.

SHOULD ATTEMPT
7. Deterministic Retrieval Metrics
If queries.json also contains optional expected evidence annotations, compute deterministic retrieval metrics such as recall@k or hit@k in code.

Save to retrieval_metrics.json.

Your implementation should gracefully skip this if annotations are absent.

8. Regenerated Answer After Audit Failure
For any query whose audit has hallucination_risk = high or audit_label = fail, generate one revised answer using the audited final context.

Save to revised_answers.json.

The revised answer must be more conservative and preserve citation discipline.

STRETCH
9. Retrieval Error Analysis
Produce retrieval_error_analysis.json classifying failure causes such as:

{
  "query_id": "string",
  "failure_type": "ranking | chunking | ambiguity | corpus_gap",
  "description": "string"
}
This should be based on observable evidence from retrieval and audit outputs, not only freeform opinion.

10. Simple Configurable Retrieval Mode
Support at least two retrieval modes selectable by config, for example:

keyword
embedding
Record the selected mode in index_metadata.json and ensure validation checks it.

REQUIRED ARTIFACTS
Your repository must produce:

documents/
queries.json
policy.json
chunks.json
index_metadata.json
retrieval_results.json
draft_answers.json
review_overrides.json
answer_audit.json
final_report.md
retrieval_metrics.json, if attempted
revised_answers.json, if attempted
retrieval_error_analysis.json, if attempted
llm_calls.jsonl
llm_calls.jsonl REQUIREMENTS
Log one JSON object per LLM call.

Each record must include:

{
  "stage": "string",
  "query_id": "string | null",
  "timestamp": "ISO-8601 timestamp",
  "provider": "string",
  "model": "string",
  "prompt_hash": "string",
  "input_artifacts": ["path"],
  "output_artifact": "path"
}
There must be separate records for:

each Stage 1 draft-answer generation call
each Stage 2 audit call
each revised-answer call, if implemented
VALIDATION REQUIREMENTS
The repository must include a validation command, for example:

make validate
or:

python validate.py
The validation command must check that:

required artifacts exist
JSON files are valid
documents, queries, and policy were read from disk
chunking happened before any LLM call
every query has retrieval results
every draft answer label uses only allowed labels from policy.json
citations in each draft answer refer only to retrieved chunk IDs for that query
each query has its own audit LLM call record
audit was run after human review
overrides are saved and applied to audit inputs
final report reflects reviewed final context, not only original retrieval
llm_calls.jsonl contains separate records for required stages
EXECUTION REQUIREMENTS
The evaluator will run the pipeline from a clean checkout.

Generated artifacts may be deleted before evaluation.

The evaluator may replace the corpus and query files with equivalent fixtures.

Static precomputed outputs are not sufficient.

The solution must actually run the staged pipeline and regenerate the required artifacts.

TOOLS
Any programming language may be used.

Any LLM provider or AI tooling may be used.

Any local retrieval library may be used.

TECHNICAL CONSTRAINTS
Read documents/, queries.json, and policy.json from disk.
Chunking must be deterministic code.
Retrieval must be reproducible for the same inputs and config.
Stage 1 must use only retrieved chunks for grounding.
Stage 2 must use final context after any human override.
Queries must not be batched in audit.
The human review checkpoint must be interactive and able to modify downstream audit inputs.
Outputs must clearly separate supported answers from unsupported or weakly supported answers.
Do not present outside knowledge as corpus-grounded evidence.
Tools allowed:
Any AI tools, editors, browsers, terminals — work naturally.
Screen Share
ON
Camera
ON
Microphone
ON
Audio detected
Microphone active ✓

MacBook Air Microphone (Built-in)
