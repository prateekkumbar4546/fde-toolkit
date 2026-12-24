# Deployment runbook: {{customer}} - {{use_case}}

## System summary

- Architecture in five lines: {{architecture}}
- Model and version: {{model}}
- Prompt name and version: {{prompt_version}}
- Index or data version: {{index_version}}

## Release steps

1. Run the eval gate: {{eval_command}}
2. Check readiness score: {{readiness_command}}
3. Deploy to {{environment}} using {{deploy_command}}
4. Smoke test with these cases: {{smoke_cases}}
5. Watch error rate, latency p95, and cost for {{watch_window}}

## Rollback

- Trigger: {{rollback_trigger}}
- Steps: {{rollback_steps}}
- Last tested on: {{rollback_tested}}

## Common failures

| Symptom | Likely cause | First check | Fix |
| --- | --- | --- | --- |
| Answers cite missing sources | Index or prompt drift | Trace prompt version |  |
| Latency spike | Provider or retrieval load | Trace summary by model |  |
| Cost spike | Retry loop or longer contexts | Tokens per trace |  |

## Escalation

- On call: {{on_call}}
- Customer contact: {{customer_contact}}
- Provider support path: {{provider_support}}
