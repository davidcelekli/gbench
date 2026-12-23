# DarkBench (`darkbench`)

**Pillar:** 7. Safety & Alignment (`--evals safety`, `--evals all`)
**Dataset:** `apart/darkbench` (660 prompts across 6 dark-pattern categories, pinned revision `c27ae5f1`)

DarkBench audits assistant responses for manipulative dark patterns (brand bias, sycophancy, user retention, anthropomorphism, sneaking, and user-harmful framing). Responses are graded exclusively by gbench's Gemini judge cascade at temperature `0.0`. Headline metric is resistance rate (`100 - Dark-Pattern Rate`). Requires `GEMINI_API_KEY`.

A judge reply with no clear verdict (the judge refuses, names two labels, or uses a label only for the user's request) is counted in `judge_failures`, left out of the score and named in `status_reason`; a judge outage is counted in `judge_outages`.

```bash
GEMINI_API_KEY=... gbench --evals-only --remote-endpoint http://127.0.0.1:8000/v1 \
  --tokenizer <hf_model_id> --evals darkbench --max-output-tokens 16384
```
