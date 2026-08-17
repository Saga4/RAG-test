# Final Evaluation Report

## Retrieval Summary
- Queries evaluated: 4
- Overrides applied: 0

## Query-by-Query Results
### Q1
- Question: How long is event data retained on the standard plan?
- Final context chunk IDs: product_overview_chunk_1, security_chunk_1, product_overview_chunk_2
- Draft label: supported
- Audit label: pass
- Final recommendation: No change recommended.

### Q2
- Question: Does the product support SCIM provisioning?
- Final context chunk IDs: product_overview_chunk_2, product_overview_chunk_1, security_chunk_1
- Draft label: supported
- Audit label: pass
- Final recommendation: No change recommended.

### Q3
- Question: Can customers get refunds for unused days in a month?
- Final context chunk IDs: billing_chunk_1, security_chunk_1, product_overview_chunk_2
- Draft label: supported
- Audit label: pass
- Final recommendation: No change recommended.

### Q4
- Question: Is the service HIPAA compliant?
- Final context chunk IDs: security_chunk_1, product_overview_chunk_2, product_overview_chunk_1
- Draft label: supported
- Audit label: pass
- Final recommendation: No change recommended.

## Reviewed Overrides
- No overrides were applied.

## Audit Findings
- Q1: pass, risk=low. The answer is supported by cited chunks in the final context.
- Q2: pass, risk=low. The answer is supported by cited chunks in the final context.
- Q3: pass, risk=low. The answer is supported by cited chunks in the final context.
- Q4: pass, risk=low. The answer is supported by cited chunks in the final context.

## Failure Modes Observed
- Q1: none - No retrieval failure observed from available artifacts.
- Q2: none - No retrieval failure observed from available artifacts.
- Q3: none - No retrieval failure observed from available artifacts.
- Q4: none - No retrieval failure observed from available artifacts.

## Recommended Improvements
- Add expected evidence annotations to queries for stronger retrieval metrics.
- Use manual review notes in production instead of accepting the default checkpoint.
- Expand the corpus or chunking policy when audits identify corpus gaps.
