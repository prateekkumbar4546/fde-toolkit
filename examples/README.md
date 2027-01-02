# Synthetic examples

Every file in this folder is synthetic data invented for trying the CLI.
It does not describe a real customer, model, price list, or deployment.

```bash
fde-toolkit rag-eval examples/synthetic-rag-cases.json
fde-toolkit traces examples/synthetic-traces.jsonl --pricing examples/synthetic-pricing.json
fde-toolkit prompts examples/synthetic-prompt-registry.json list
fde-toolkit readiness examples/synthetic-readiness-answers.json
fde-toolkit gate examples/synthetic-gate-config.json
fde-toolkit canary examples/synthetic-canary-config.json
fde-toolkit shadow examples/synthetic-shadow-config.json
fde-toolkit inference-budget examples/synthetic-inference-budget-config.json
fde-toolkit checkpoint-gate examples/synthetic-checkpoint-gate-config.json
fde-toolkit prompt-gate examples/synthetic-prompt-gate-config.json
fde-toolkit slo-burn examples/synthetic-slo-burn-config.json
fde-toolkit embedding-gate examples/synthetic-embedding-gate-config.json
fde-toolkit rollback-gate examples/synthetic-rollback-gate-config.json
fde-toolkit flag-gate examples/synthetic-flag-gate-config.json
fde-toolkit tokenizer-gate examples/synthetic-tokenizer-gate-config.json
fde-toolkit quantization-gate examples/synthetic-quantization-gate-config.json
fde-toolkit adapter-gate examples/synthetic-adapter-gate-config.json
fde-toolkit speculative-gate examples/synthetic-speculative-gate-config.json
fde-toolkit prompt-cache-gate examples/synthetic-prompt-cache-gate-config.json
fde-toolkit scheduler-gate examples/synthetic-scheduler-gate-config.json
fde-toolkit calibration-gate examples/synthetic-calibration-gate-config.json
fde-toolkit routing-gate examples/synthetic-routing-gate-config.json
fde-toolkit context-gate examples/synthetic-context-gate-config.json
```
