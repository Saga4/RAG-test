# Replayable Mini RAG Pipeline

This repository implements the staged RAG challenge from `prompts/prompt1.md` and `prompts/prompt2.md`.

Run the deterministic sample without external network calls:

```bash
python3 main.py
python3 validate.py
```

Use Azure OpenAI/Foundry generation explicitly, using `.env`:

```bash
python3 main.py --llm-mode azure
```

Use the interactive human review checkpoint:

```bash
python3 main.py --interactive-review
```

Required artifacts are regenerated at repository root: `chunks.json`, `index_metadata.json`, `retrieval_results.json`, `draft_answers.json`, `review_overrides.json`, `answer_audit.json`, `final_report.md`, and `llm_calls.jsonl`. Stage contract artifacts are also written to `artifacts/`.
