# Data readiness: {{customer}} - {{use_case}}

## Sources

| Source | Owner | Format | Volume | Refresh | Access status |
| --- | --- | --- | --- | --- | --- |
| {{source_1}} |  |  |  |  |  |

## Quality profile

- Coverage: what share of real cases does the data represent?
- Freshness: how old is the newest record, and does it matter?
- Duplicates and conflicting versions: {{duplicates}}
- Missing fields that the use case needs: {{missing_fields}}
- Known bad slices (old formats, migrated records): {{bad_slices}}

## Sensitivity

- PII or regulated data present: {{sensitive_data}}
- What may be sent to a model, and what must never be: {{model_boundary}}
- Retention and deletion requirements: {{retention}}

## Retrieval shape (for RAG)

- Document types and average length: {{doc_shape}}
- Chunking approach and why: {{chunking}}
- Metadata available for filtering (date, owner, permissions): {{metadata}}
- Permission model: who may see which documents? {{permissions}}

## Gaps and owners

| Gap | Impact | Owner | Due |
| --- | --- | --- | --- |
|  |  |  |  |
