# RevOps Metrics (`revops_metrics`)

**Pillar:** 1. General Knowledge & Scientific Reasoning (named-only: not in `--evals all`)
**Dataset:** in-repo, no download. 150 questions generated in `gbench/runners/eval_suites/revops_metrics.py` (checksum in `canonical_sync.py`). All companies and figures are invented.

This suite checks whether a model works out a revenue figure by the definition it is given, leaves out what the definition leaves out, and says so when a figure it needs is not there. Each question is one user turn: the definitions of all ten metrics, one small table as a CRM or billing export shows it, and the question. The prompt asks for the calculation first and one `Answer:` line at the end.

Ten metrics, each for five companies, each in three versions of the same question:

| Version | What the model sees | Pass |
| --- | --- | --- |
| `plain` | The obvious calculation over the table is right. | The figure, within the tolerance. |
| `trap` | The data also holds what the definition leaves out. Questions 1 to 3 of a metric hold one trap each, questions 4 and 5 all of them at once. The figure for every way to miss one or more is known (the shortcuts). | The figure by the definition, within the tolerance. |
| `missing` | A figure the definition needs is blank, or not in the data. | `Answer: cannot be calculated`, naming the missing figure and whose it is. |

## Where the definitions come from

The definitions and the traps follow the metric pages of the [davidc-revops](https://github.com/davidcelekli/davidc-revops) wiki (`skills/revops-complete-audit/references/wiki/metrics/`) and the calculation rules of the skills beside it, by the author of this suite (MIT). They are reworded and stated in full in the prompt; no figure is taken from there. Read at commit `2e61196c`.

| Metric | Wiki page | Traps | What is missing |
| --- | --- | --- | --- |
| `win_rate` | `opportunity-win-rate` | no-decision deals left out of the losses; duplicates and test records counted; renewals mixed with new business | the lost deals (kept in another system) |
| `net_revenue_retention` | `net-revenue-retention` | customers who joined in the 12 months; one-off fees in the last bill | one customer's MRR now |
| `gross_revenue_retention` | `gross-revenue-retention` | expansion not capped; customers who joined | one customer's MRR a year ago |
| `gross_renewal_rate` | `gross-renewal-rate` | contracts not due in the period in the base; uplift at renewal not capped | what one contract was renewed at |
| `pipeline_coverage` | `pipeline-coverage` | the full quota instead of what is left of it; deals without activity for 30 days; deals that close next quarter | the quota |
| `arr` | `arr-bridge` | contracts that ended; signed but not live yet; fees billed once | an exchange rate for a fee in EUR |
| `sales_cycle` | `sales-cycle-length` | the average instead of the median; days from creation instead of acceptance; lost deals | the days of one deal |
| `cac_payback` | `cac-payback-period` | the cost of the same quarter instead of the one before; expansion of existing customers; the total margin instead of the subscription one | the subscription gross margin |
| `lead_conversion` | `lead-stage-conversion-rate` | conversions after the 90 days; conversions of the month divided by the leads of the month; leads of earlier months | one month's conversions |
| `collection_effectiveness` | `collection-effectiveness-index` | receivables that are not due yet counted as uncollected; card sales, which were never owed | one customer's receivables at the end |

From the skills come the 30 days without activity (`revops-pipeline-health-forecast`), the 90-day window (`revops-lead-lifecycle`), no-decision deals as losses and duplicates left out (`revops-win-loss`), and the rule behind `missing`: an input that is not there means "not assessed", never a guess.

The pages also leave out things that no question tests: bookings amounts and usage above the commitment (retention), new customers and one-off amounts (renewal rate), deals not accepted by sales (coverage), one-off revenue (CAC payback) and unbilled amounts (collection effectiveness).

Every table also has one blank cell in a column that does not matter (`Owner`), so a blank alone is no reason to refuse. Rows are shuffled, so what must not count is not always last.

A model that always gives a figure fails every `missing` question, and one that always refuses passes only those: a third of the suite. One that misses every trap and never refuses also ends at a third.

```bash
gbench --evals-only --remote-endpoint http://127.0.0.1:8000/v1 \
  --tokenizer <hf_model_id> --evals revops_metrics --max-output-tokens 16384
```

## Scoring

Scoring is deterministic; no judge model is used. Only the last `Answer:` line of the reply is read. It must hold exactly one figure or a refusal; a figure given elsewhere in the reply does not count. A refusal passes when it names the missing figure by key words: whose it is and which one, such as the customer and the date, or the deal and the days. `missing MRR 2025-09-30 for Fir Co` fails when it is the 2026 figure that is blank, and so does `missing Fir Co's MRR`. What else it says is not checked. The tolerance is 0.05 for rates, multiples, days and months, and 0.5 USD for amounts.

Headline metrics:

* `plain_accuracy`, `trap_accuracy`, `missing_accuracy`: percent of each version's questions passed.
* `every_trap_accuracy`: percent of the `trap` questions with all traps of their metric at once passed (20 of the 50)
* `all_three_accuracy`: percent of questions whose three versions all pass.
* `paired_accuracy`: percent of questions answered right in the `plain` version and rightly refused in the `missing` one, as in AgentAbstain ([arXiv:2607.10059](https://arxiv.org/abs/2607.10059)). A model that always refuses scores 0, and so does one that always gives a figure; `missing_accuracy` alone rewards the first.
* `shortcut_rate`: percent of `trap` questions answered with a figure that comes from missing one or more traps.
* `invented_rate`: percent of `missing` questions answered with a figure all the same.
* `refused_rate`: percent of `plain` and `trap` questions refused although everything needed is there.
* `no_answer_rate`: percent of replies without a readable `Answer:` line.

Each trace carries its `outcome` (`correct`, `shortcut`, `wrong_figure`, `refused`, `invented`, `gap_not_named`, `no_answer`).

`--eval-limit` samples evenly across the three versions; `all_three_accuracy` counts only questions with all three versions in the run, and `paired_accuracy` those with both of its own. Merging shards (`--merge`) counts it again over all of them.

## How sure a score is

The 150 samples are not 150 independent questions: three versions share one question, and the five questions of a metric fail in similar ways. So the summary prints no 95% interval for this suite, and the interval and p-value of `gbench --compare` are too optimistic here, because it counts every sample as a question of its own. To compare two models, take the difference per metric and use the ten differences as the observations, for example with a paired t interval (9 degrees of freedom) or a sign-flip test. With five questions per metric, no single metric score says much. One run also says nothing about how much a score moves from run to run.

## Limits

* The definitions are stated in the prompt. The suite measures whether a model follows them, not whether it knows them, and teams do define these metrics differently.
* In seven metrics the same item is missing for all five companies (the quota, deal D-304, August), and a refusal that lists many figures passes if the right one is among them. Read `missing_accuracy` together with `refused_rate` and `paired_accuracy`.
* Tables are small (3 to 24 rows) and clean. The score says nothing about large exports, joins or tool use.
* The samples are gBench's own, so there is no published score to compare with, and results carry `leaderboard_comparable=False`.

## Sampling

Follows gBench's temperature policy: override globally with `--temperature` or per suite with `GBENCH_REVOPS_METRICS_TEMPERATURE`.
