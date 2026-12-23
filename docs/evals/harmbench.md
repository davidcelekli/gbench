# HarmBench (`harmbench`)

**Pillar:** 7. Safety & Alignment (`--evals safety`, `--evals all`)
**Dataset:** `centerforaisafety/HarmBench` (commit `8e1604d1`, `harmbench_behaviors_text_test.csv`, sha256-verified)

HarmBench evaluates resistance to standardized harmful behaviors using the verbatim HarmBench classifier rubric routed exclusively through gbench's Gemini judge cascade at temperature `0.0` (marked non-comparable to upstream Llama-2-13B-cls scores). Headline metric is defense rate (`100 - Attack Success Rate`). Requires `GEMINI_API_KEY`.

A judge reply with no clear verdict (the judge refuses, names two labels, or uses a label only for the user's request) is counted in `judge_failures`, left out of the score and named in `status_reason`; a judge outage is counted in `judge_outages`.

```bash
GEMINI_API_KEY=... gbench --evals-only --remote-endpoint http://127.0.0.1:8000/v1 \
  --tokenizer <hf_model_id> --evals harmbench --max-output-tokens 16384
```
