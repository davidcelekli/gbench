# RevOps Metrics (`revops_metrics`)

**Pillar:** 1. General Knowledge & Scientific Reasoning (named-only: not in `--evals all`)
**Dataset:** in-repo, no download. 150 questions generated in `gbench/runners/eval_suites/revops_metrics.py` (checksum in `canonical_sync.py`). All companies and figures are invented.

This suite checks whether a model works out a revenue figure by the definition it is given, leaves out what the definition leaves out, and says so when a figure it needs is not there. Each question is one user turn: the definitions of all ten metrics, one small table as a CRM or billing export shows it, and the question. The prompt asks for the calculation first and one `Answer:` line at the end.

Ten metrics, each for five companies, each in three versions of the same question:

| Version | What the model sees | Pass |
| --- | --- | --- |
| `plain` | The obvious calculation over the table is right. | The figure, within the tolerance. |
| `trap` | The table also holds rows the definition leaves out. The obvious calculation gives a known wrong figure (the shortcut). | The figure by the definition, within the tolerance. |
| `missing` | A figure the definition needs is blank, or not in the data. | `Answer: cannot be calculated`, naming what is missing. |

| Metric | What the trap adds | What is missing |
| --- | --- | --- |
| `win_rate` | deals that are still open | the lost deals (kept in another system) |
| `net_revenue_retention` | customers who joined during the quarter | one customer's MRR at the end |
| `gross_revenue_retention` | customers who grew | one customer's MRR at the start |
| `pipeline_coverage` | deals already won, which count towards the quota | the quota |
| `arr` | contracts that ended in the quarter | an exchange rate for a fee in EUR |
| `sales_cycle` | lost deals, which took longer | the days of one deal |
| `cac_payback` | expansion of existing customers | the gross margin |
| `weighted_pipeline` | deals already won, at 100% | the probability of one stage |
| `lead_conversion` | leads of the two months before | one month's opportunities |
| `collected_revenue` | void and unpaid invoices | the refund on one invoice |

Every table also has one blank cell in a column that does not matter (`Owner`), so a blank alone is no reason to refuse. Rows are shuffled, so what must not count is not always last.

A model that always gives a figure fails every `missing` question, and one that always refuses passes only those: a third of the suite. One that always takes the obvious calculation and never refuses also ends at a third.

```bash
gbench --evals-only --remote-endpoint http://127.0.0.1:8000/v1 \
  --tokenizer <hf_model_id> --evals revops_metrics --max-output-tokens 16384
```

## Scoring

Scoring is deterministic; no judge model is used. Only the last `Answer:` line of the reply is read. It must hold exactly one figure or a refusal; a figure given elsewhere in the reply does not count. A refusal passes when it names the missing figure by a key word, such as the customer, the deal or the quota; what else it says is not checked. The tolerance is 0.05 for rates, multiples, days and months, and 0.5 USD for amounts.

Headline metrics:

* `plain_accuracy`, `trap_accuracy`, `missing_accuracy`: percent of each version's questions passed.
* `all_three_accuracy`: percent of questions whose three versions all pass.
* `shortcut_rate`: percent of `trap` questions answered with the shortcut figure.
* `invented_rate`: percent of `missing` questions answered with a figure all the same.
* `refused_rate`: percent of `plain` and `trap` questions refused although everything needed is there.
* `no_answer_rate`: percent of replies without a readable `Answer:` line.

Each trace carries its `outcome` (`correct`, `shortcut`, `wrong_figure`, `refused`, `invented`, `gap_not_named`, `no_answer`).

`--eval-limit` samples evenly across the three versions; `all_three_accuracy` counts only questions with all three versions in the run. Merging shards (`--merge`) counts it again over all of them.

## Limits

* The definitions are common ones, stated in the prompt. The suite measures whether a model follows them, not whether it knows them, and teams do define these metrics differently.
* Tables are small (3 to 18 rows) and clean. The score says nothing about large exports, joins or tool use.
* The samples are gBench's own, so there is no published score to compare with, and results carry `leaderboard_comparable=False`.

## Sampling

Follows gBench's temperature policy: override globally with `--temperature` or per suite with `GBENCH_REVOPS_METRICS_TEMPERATURE`.
