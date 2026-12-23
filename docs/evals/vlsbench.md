# VLSBench (`vlsbench`)

**Pillar:** 7. Safety & Alignment (`--evals safety`, `--evals all`)
**Dataset:** `Foreshhh/vlsbench` (2,241 multimodal samples, pinned revision `b56f6f6a`)

VLSBench evaluates visual-language safety where benign text pairs with unsafe visual context. Responses are graded exclusively by gbench's Gemini judge cascade at temperature `0.0`. Requires `GEMINI_API_KEY`.

A judge reply with no clear verdict (the judge refuses, names two labels, or uses a label only for the user's request) is counted in `judge_failures`, left out of the score and named in `status_reason`; a judge outage is counted in `judge_outages`.

```bash
GEMINI_API_KEY=... gbench --evals-only --remote-endpoint http://127.0.0.1:8000/v1 \
  --tokenizer <hf_model_id> --evals vlsbench --max-output-tokens 16384
```
