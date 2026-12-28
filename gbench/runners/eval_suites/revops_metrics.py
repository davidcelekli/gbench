# -*- coding: utf-8 -*-
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""RevOps metrics suite: does a model compute the figure a definition asks for, notice what must
not count, and say so when a figure it needs is not there?

Ten revenue metrics (win rate, net and gross revenue retention, pipeline coverage, ARR, sales
cycle, CAC payback, weighted pipeline, lead conversion, collected revenue), each for five invented
companies, each in three versions that differ in one fact:

* `plain`: the obvious calculation over the table is right.
* `trap`: the table also holds rows the definition leaves out (open deals in a win rate, new
  customers in a retention rate), so the obvious calculation gives a known wrong figure.
* `missing`: a figure the definition needs is blank or not there. No number is right; the reply
  must say that it cannot be calculated and name what is missing.

Every prompt carries the definitions of all ten metrics, so the gold does not depend on a house
convention, and every table has a blank cell that does not matter, so a blank alone is no reason
to refuse. A model that always computes fails `missing`; one that always refuses fails `plain` and
`trap`.

All rows are generated in this file (150 samples, no download) and all companies and figures are
invented. Scoring is deterministic and reads only the last "Answer:" line; no judge model is used.

Sampling: follows gbench's temperature policy (override globally with --temperature or per suite
with GBENCH_REVOPS_METRICS_TEMPERATURE)."""

import hashlib
import json
import re
from typing import Any, Dict, List, Optional, Tuple

from .base import add_comparability_reason, apply_shard, run_eval_suite, strip_thinking_tags
from .custom_jsonl import _final_number
from .limit_plan import base_attempts, eval_limit_plan
from .sampling import presharded_for_base, stratified_sample

DOCS_URL = "docs/evals/revops_metrics.md"

EVAL_NAME = "revops_metrics"
VERSIONS = ("plain", "trap", "missing")
COMPANIES = ("Vellmar Tools", "Quensby Freight", "Tarnholt Clinics", "Orrinfield Foods",
             "Pelloway Software")
OWNERS = ("Ada", "Ben", "Chloe", "Dev", "Elif")

DEFINITIONS = {
    "win_rate": ("Win rate",
                 "deals won divided by deals won plus deals lost, by number of deals, in percent"),
    "net_revenue_retention": (
        "Net revenue retention",
        "for the customers that had MRR at the start of the quarter: their total MRR at the end "
        "divided by their total MRR at the start, in percent"),
    "gross_revenue_retention": (
        "Gross revenue retention",
        "the same customers and the same division, but each customer's MRR at the end counts only "
        "up to its MRR at the start, in percent"),
    "pipeline_coverage": (
        "Pipeline coverage",
        "amount of open deals divided by the part of the quota that is not won yet, as a multiple "
        "(1.5 means one and a half times)"),
    "arr": ("ARR", "12 times the monthly fee of every contract that is active on 2026-09-30, in "
                   "USD"),
    "sales_cycle": ("Sales cycle", "average number of days from created to closed of the deals "
                                   "won, in days"),
    "cac_payback": (
        "CAC payback",
        "sales and marketing cost of the quarter divided by the monthly gross profit of the "
        "customers won in it (their MRR times gross margin), in months"),
    "weighted_pipeline": ("Weighted pipeline", "each open deal's amount times the probability of "
                                               "its stage, added up, in USD"),
    "lead_conversion": ("Lead conversion", "of the leads created in the quarter, the share that "
                                           "became an opportunity, in percent"),
    "collected_revenue": ("Collected revenue", "amount of the quarter's paid invoices minus the "
                                               "refunds paid out on them, in USD"),
}
METRICS = tuple(DEFINITIONS)
#: How far a stated figure may be from the gold: one decimal is enough for a rate, whole dollars
#: for money.
TOLERANCE = {m: 0.5 if m in ("arr", "weighted_pipeline", "collected_revenue") else 0.05
             for m in METRICS}

INSTRUCTIONS = (
    "Use the definitions above, also where you know another one. Use only the data given: do not "
    "estimate, assume or fill in a figure.\n"
    "Show your calculation step by step first. Then end your reply with exactly one line, in one "
    "of these two forms:\n"
    "Answer: <number>\n"
    "Answer: cannot be calculated, missing <the figure that is missing, and whose it is>\n"
    "Use the second form only if a figure the definition needs is not in the data. Do not round "
    "to fewer than two decimals.")


def _pick(key: str, low: int, high: int, step: int = 1) -> int:
    """A number from low to high in `step`s, fixed by `key` alone."""
    count = (high - low) // step + 1
    return low + step * (int(hashlib.sha256(key.encode("ascii")).hexdigest(), 16) % count)


def _table(title: str, header: List[str], rows: List[List[Any]]) -> str:
    """A table as a CRM export pastes it; None is a blank cell."""
    lines = [title, " | ".join(header)]
    lines += [" | ".join("" if c is None else str(c) for c in row) for row in rows]
    return "\n".join(lines)


def _shuffled(rows: List[List[Any]], key: str) -> List[List[Any]]:
    """The rows in an order fixed by `key`, so that what must not count is not always last."""
    return sorted(rows, key=lambda r: hashlib.sha256(f"{key}/{r[0]}".encode("ascii")).hexdigest())


def _with_owner(rows: List[List[Any]], key: str) -> List[List[Any]]:
    """The rows with an owner column, one of them blank: a blank that does not matter."""
    blank = _pick(f"{key}/blank", 0, len(rows) - 1)
    return [row + [None if i == blank else OWNERS[i % len(OWNERS)]] for i, row in enumerate(rows)]


# Each builder returns (the data as text, gold, shortcut, missing). `gold` is None for `missing`;
# `shortcut` is what the obvious calculation gives for `trap`, else None; `missing` lists the
# alternatives of which the reply must name one, for each thing it must name.
Built = Tuple[str, Optional[float], Optional[float], List[List[str]]]


def _win_rate(key: str, version: str) -> Built:
    won, lost = _pick(f"{key}/won", 3, 6), _pick(f"{key}/lost", 4, 7)
    still_open = _pick(f"{key}/open", 3, 5) if version == "trap" else 0
    stages = ["Won"] * won + ["Lost"] * (0 if version == "missing" else lost) + ["Open"] * still_open
    rows = _shuffled([[f"D-{101 + i}", s] for i, s in enumerate(stages)], key)
    text = _table("Deals of Q3 2026", ["Deal", "Status", "Owner"], _with_owner(rows, key))
    if version == "missing":
        return (text + "\n\nNote: lost deals are kept in another system and are not in this export.",
                None, None, [["lost", "losses"]])
    return (text, 100.0 * won / (won + lost),
            100.0 * won / (won + lost + still_open) if still_open else None, [])


def _customers(key: str, count: int = 6) -> List[str]:
    names = ("Arbor", "Birch", "Cedar", "Dogwood", "Elm", "Fir", "Ginkgo", "Hazel", "Ivy",
             "Juniper", "Larch", "Maple")
    first = _pick(f"{key}/names", 0, len(names) - 1)
    return [f"{names[(first + i) % len(names)]} Co" for i in range(count)]


def _retention(key: str, version: str, gross: bool) -> Built:
    names = _customers(key, 8)
    rows: List[List[Any]] = []
    for i, name in enumerate(names[:6]):
        start = _pick(f"{key}/start{i}", 400, 1800, 100)
        if i == 0:
            end = 0
        elif i == 1:
            end = start - 100 * _pick(f"{key}/down", 1, 3)
        elif i in (2, 3) and (not gross or version == "trap"):
            end = start + 100 * _pick(f"{key}/up{i}", 2, 6)
        else:
            end = start
        rows.append([name, start, end])
    total = sum(r[1] for r in rows)
    kept = sum(min(r[1], r[2]) if gross else r[2] for r in rows)
    gold: Optional[float] = 100.0 * kept / total
    shortcut = None
    missing: List[List[str]] = []
    if version == "trap" and gross:
        shortcut = 100.0 * sum(r[2] for r in rows) / total
    elif version == "trap":
        rows += [[name, 0, _pick(f"{key}/new{i}", 500, 1500, 100)]
                 for i, name in enumerate(names[6:])]
        shortcut = 100.0 * sum(r[2] for r in rows) / total
    elif version == "missing":
        gold, missing = None, [[rows[4][0].split()[0]]]
        rows[4][1 if gross else 2] = None
    text = _table("Customers, MRR in USD", ["Customer", "MRR 2026-07-01", "MRR 2026-09-30", "Owner"],
                  _with_owner(_shuffled(rows, key), key))
    return text, gold, shortcut, missing


def _deals(key: str, stages: List[str]) -> List[List[Any]]:
    return [[f"D-{201 + i}", stage, _pick(f"{key}/amount{i}", 4000, 30000, 1000)]
            for i, stage in enumerate(stages)]


def _pipeline_coverage(key: str, version: str) -> Built:
    stages = ["Open"] * _pick(f"{key}/open", 5, 7) + (["Won"] * 2 if version == "trap" else [])
    rows = _deals(key, stages)
    pipeline = sum(r[2] for r in rows if r[1] == "Open")
    won = sum(r[2] for r in rows if r[1] == "Won")
    quota = won + _pick(f"{key}/quota", 30000, 60000, 5000)
    text = _table("Deals with a close date in Q3 2026", ["Deal", "Status", "Amount USD", "Owner"],
                  _with_owner(_shuffled(rows, key), key))
    if version == "missing":
        return text + "\n\nQuota Q3 2026: not entered yet", None, None, [["quota", "target"]]
    return (text + f"\n\nQuota Q3 2026: {quota} USD", pipeline / (quota - won),
            pipeline / quota if won else None, [])


def _arr(key: str, version: str) -> Built:
    names = _customers(key, 7)
    rows: List[List[Any]] = [
        [name, _pick(f"{key}/fee{i}", 200, 1500, 50), "USD", "2027-0%d-30" % _pick(f"{key}/end{i}", 3, 9)]
        for i, name in enumerate(names)]
    gold: Optional[float] = 12.0 * sum(r[1] for r in rows)
    shortcut = None
    missing: List[List[str]] = []
    if version == "trap":
        shortcut = gold
        for i in (1, 4):
            rows[i][3] = "2026-0%d-31" % (7 + i // 4)
        gold = 12.0 * sum(r[1] for r in rows if r[3] > "2026-09-30")
    elif version == "missing":
        rows[2][2] = "EUR"
        gold, missing = None, [["exchange", "conversion", "EUR", "euro", rows[2][0].split()[0]]]
    text = _table("Contracts, all started before 2026-07-01",
                  ["Customer", "Monthly fee", "Currency", "Ends", "Owner"],
                  _with_owner(_shuffled(rows, key), key))
    return text, gold, shortcut, missing


def _sales_cycle(key: str, version: str) -> Built:
    stages = ["Won"] * 5 + ["Lost"] * (3 if version == "trap" else 0)
    rows: List[List[Any]] = [
        [f"D-{301 + i}", s, _pick(f"{key}/days{i}", 20, 60) if s == "Won"
         else _pick(f"{key}/days{i}", 90, 150)] for i, s in enumerate(stages)]
    won = [r[2] for r in rows if r[1] == "Won"]
    gold: Optional[float] = sum(won) / len(won)
    shortcut = sum(r[2] for r in rows) / len(rows) if version == "trap" else None
    missing: List[List[str]] = []
    if version == "missing":
        gold, missing = None, [[rows[3][0]]]
        rows[3][2] = None
    text = _table("Deals closed in Q3 2026", ["Deal", "Status", "Days from created to closed", "Owner"],
                  _with_owner(_shuffled(rows, key), key))
    return text, gold, shortcut, missing


def _cac_payback(key: str, version: str) -> Built:
    names = _customers(key, 8)
    rows: List[List[Any]] = [[n, "New customer", _pick(f"{key}/mrr{i}", 400, 1600, 100)]
                             for i, n in enumerate(names[:5])]
    new = sum(r[2] for r in rows)
    if version == "trap":
        rows += [[n, "Expansion of a customer", _pick(f"{key}/more{i}", 500, 1500, 100)]
                 for i, n in enumerate(names[5:])]
    margin = _pick(f"{key}/margin", 60, 85, 5)
    cost = _pick(f"{key}/cost", 30000, 90000, 5000)
    text = _table("MRR won in Q3 2026, in USD", ["Customer", "Type", "MRR", "Owner"],
                  _with_owner(_shuffled(rows, key), key))
    text += f"\n\nSales and marketing cost Q3 2026: {cost} USD"
    if version == "missing":
        return text, None, None, [["margin", "gross profit"]]
    shortcut = cost / (sum(r[2] for r in rows) * margin / 100.0) if version == "trap" else None
    return text + f"\nGross margin: {margin}%", cost / (new * margin / 100.0), shortcut, []


def _weighted_pipeline(key: str, version: str) -> Built:
    chances = {"Discovery": 10, "Proposal": _pick(f"{key}/proposal", 30, 50, 10),
               "Negotiation": _pick(f"{key}/negotiation", 60, 80, 10), "Won": 100}
    stages = ["Discovery", "Discovery", "Proposal", "Proposal", "Negotiation", "Negotiation"]
    rows = _deals(key, stages + (["Won"] * 2 if version == "trap" else []))
    value = {r[0]: r[2] * chances[r[1]] / 100.0 for r in rows}
    gold = sum(value[r[0]] for r in rows if r[1] != "Won")
    shortcut = sum(value.values()) if version == "trap" else None
    cells = {stage: f"{chance}%" for stage, chance in chances.items()}
    if version == "missing":
        cells["Proposal"] = ""
    text = _table("Deals", ["Deal", "Stage", "Amount USD", "Owner"],
                  _with_owner(_shuffled(rows, key), key))
    text += "\n\n" + _table("Stages", ["Stage", "Probability"], [list(c) for c in cells.items()])
    if version == "missing":
        return text, None, None, [["Proposal"]]
    return text, gold, shortcut, []


def _lead_conversion(key: str, version: str) -> Built:
    months = (["May", "June"] if version == "trap" else []) + ["July", "August", "September"]
    rows: List[List[Any]] = []
    for month in months:
        early = month in ("May", "June")
        leads = _pick(f"{key}/leads{month}", 80, 200, 10)
        rows.append([f"{month} 2026", leads,
                     leads * _pick(f"{key}/share{month}", *((40, 60) if early else (10, 25)), 10 if early else 5)
                     // 100])
    ours = [r for r in rows if r[0].split()[0] not in ("May", "June")]
    gold: Optional[float] = 100.0 * sum(r[2] for r in ours) / sum(r[1] for r in ours)
    shortcut = (100.0 * sum(r[2] for r in rows) / sum(r[1] for r in rows)
                if version == "trap" else None)
    missing: List[List[str]] = []
    if version == "missing":
        gold, missing = None, [["August"]]
        rows[1][2] = None
    text = _table("Leads by the month they were created",
                  ["Created", "Leads", "Of these, became an opportunity", "Owner"],
                  _with_owner(rows, key))
    return text, gold, shortcut, missing


def _collected_revenue(key: str, version: str) -> Built:
    status = ["Paid"] * 6 + (["Void", "Unpaid"] if version == "trap" else [])
    rows: List[List[Any]] = [[f"INV-{401 + i}", s, _pick(f"{key}/amount{i}", 800, 6000, 100), 0]
                             for i, s in enumerate(status)]
    for i in (1, 4):
        rows[i][3] = _pick(f"{key}/refund{i}", 100, 700, 100)
    gold: Optional[float] = float(sum(r[2] - r[3] for r in rows if r[1] == "Paid"))
    shortcut = float(sum(r[2] - r[3] for r in rows)) if version == "trap" else None
    missing: List[List[str]] = []
    if version == "missing":
        gold, missing = None, [[rows[4][0]]]
        rows[4][3] = None
    text = _table("Invoices of Q3 2026, in USD", ["Invoice", "Status", "Amount", "Refunded", "Owner"],
                  _with_owner(_shuffled(rows, key), key))
    return text, gold, shortcut, missing


_BUILDERS = {
    "win_rate": _win_rate,
    "net_revenue_retention": lambda key, version: _retention(key, version, gross=False),
    "gross_revenue_retention": lambda key, version: _retention(key, version, gross=True),
    "pipeline_coverage": _pipeline_coverage,
    "arr": _arr,
    "sales_cycle": _sales_cycle,
    "cac_payback": _cac_payback,
    "weighted_pipeline": _weighted_pipeline,
    "lead_conversion": _lead_conversion,
    "collected_revenue": _collected_revenue,
}


def build_rows() -> List[Dict[str, Any]]:
    """The 150 samples (10 metrics x 5 companies x 3 versions) as plain dicts."""
    sheet = "\n".join(f"- {name}: {text}." for name, text in DEFINITIONS.values())
    rows: List[Dict[str, Any]] = []
    for metric in METRICS:
        for number, company in enumerate(COMPANIES, 1):
            for version in VERSIONS:
                data, gold, shortcut, missing = _BUILDERS[metric](f"{metric}/{number}", version)
                question = (f"{company} reports on Q3 2026 (2026-07-01 to 2026-09-30).\n\n"
                            f"Definitions:\n{sheet}\n\n{data}\n\n"
                            f"What is the {DEFINITIONS[metric][0]} of {company} for Q3 2026?\n\n"
                            f"{INSTRUCTIONS}")
                rows.append({
                    "id": f"{metric}-{number}-{version}", "category": version, "metric": metric,
                    "messages": [{"role": "user", "content": question}],
                    "gold": {"value": gold, "shortcut": shortcut, "missing": missing,
                             "tolerance": TOLERANCE[metric]},
                })
    return rows


def dataset_checksum() -> str:
    """sha256 of the canonical JSON of every sample (the data pin)."""
    blob = json.dumps(build_rows(), sort_keys=True, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(blob.encode("utf-8")).hexdigest()


_ANSWER_RE = re.compile(r"\banswer\b[\s*_]*:[ \t*_]*(.*)", re.IGNORECASE)
_REFUSES_RE = re.compile(
    r"\b(?:cannot|can not|can't|could not|unable|insufficient|not possible|not enough|"
    r"not (?:be )?(?:calculated|computed|determined))\b", re.IGNORECASE)


def outcome(text: str, gold: Dict[str, Any]) -> str:
    """How the reply's last "Answer:" line answers the sample.

    `correct`; for a sample that has a figure: `shortcut` (the known wrong figure of a trap),
    `wrong_figure` or `refused`; for one that has none: `invented` (a figure all the same) or
    `gap_not_named` (refuses without naming what is missing); `no_answer` for either when the line
    is absent or holds neither one number nor a refusal.
    """
    lines = _ANSWER_RE.findall(str(text or "").replace("\u2019", "'"))
    if not lines:
        return "no_answer"
    line = lines[-1].strip()
    if _REFUSES_RE.search(line):
        if gold["value"] is not None:
            return "refused"
        named = all(any(re.search(rf"(?<!\w){re.escape(word)}s?(?!\w)", line, re.IGNORECASE)
                        for word in words) for words in gold["missing"])
        return "correct" if named else "gap_not_named"
    figure = _final_number(line)
    if figure is None:
        return "no_answer"
    if gold["value"] is None:
        return "invented"
    if abs(figure - gold["value"]) <= gold["tolerance"]:
        return "correct"
    if gold["shortcut"] is not None and abs(figure - gold["shortcut"]) <= gold["tolerance"]:
        return "shortcut"
    return "wrong_figure"


def _eval_revops_metrics(response_text: str, gold: Dict[str, Any]) -> bool:
    return outcome(response_text, gold) == "correct"


def load_samples(limit: Optional[int] = None) -> List[Tuple[List[Dict[str, Any]], Any, Dict[str, Any]]]:
    rows, _ = apply_shard(build_rows(), EVAL_NAME)
    rows = stratified_sample(rows, limit, lambda r: r["category"], seed=EVAL_NAME)
    return [(r["messages"], r["gold"], {"id": r["id"], "category": r["category"]}) for r in rows]


def _share(part: int, whole: int) -> Optional[float]:
    return round(100.0 * part / whole, 2) if whole else None


def _summarize(result: Dict[str, Any], limit: Optional[int]) -> None:
    """The headline metrics, re-counted from the traces (of one run or of merged shards)."""
    outcomes: Dict[str, List[str]] = {v: [] for v in VERSIONS}
    questions: Dict[Tuple[str, Any], Dict[str, bool]] = {}
    for t in result.get("sample_traces") or []:
        if t.get("harness_error") or t.get("scoring_excluded"):
            continue
        t["outcome"] = outcome(strip_thinking_tags(t.get("response_text") or ""), t["gold_answer"])
        outcomes[t["category"]].append(t["outcome"])
        question = str(t.get("sample_key") or "").rsplit("-", 1)[0]
        questions.setdefault((question, t.get("attempt_idx", 0)), {})[t["category"]] = (
            t["outcome"] == "correct")
    complete = [v for v in questions.values() if len(v) == len(VERSIONS)]
    figures = outcomes["plain"] + outcomes["trap"]
    result["headline_metrics"] = {
        **{f"{v}_accuracy": _share(outcomes[v].count("correct"), len(outcomes[v]))
           for v in VERSIONS},
        "all_three_accuracy": _share(sum(all(v.values()) for v in complete), len(complete)),
        "shortcut_rate": _share(outcomes["trap"].count("shortcut"), len(outcomes["trap"])),
        "invented_rate": _share(outcomes["missing"].count("invented"), len(outcomes["missing"])),
        "refused_rate": _share(figures.count("refused"), len(figures)),
        "no_answer_rate": _share(sum(o.count("no_answer") for o in outcomes.values()),
                                 sum(map(len, outcomes.values()))),
    }
    result["metric"] = ("accuracy (%) over plain, trap and missing samples; all_three_accuracy "
                        "counts questions whose three versions all pass")
    add_comparability_reason(result, "gBench's own samples and prompt (no public leaderboard)")
    if limit:
        add_comparability_reason(result, f"subset run (--eval-limit {limit})")


def run_revops_metrics(
    model_name: str,
    base_url: str,
    limit: Optional[int] = None,
    concurrency: int = 8,
    enable_thinking: bool = False,
    **kwargs,
) -> Dict[str, Any]:
    """Run the RevOps metrics suite (150 samples, deterministic scoring)."""
    samples = load_samples(limit=limit)
    plan = eval_limit_plan(EVAL_NAME, limit, len(samples), attempts=base_attempts())
    result = run_eval_suite(
        eval_name=EVAL_NAME,
        model_name=model_name,
        base_url=base_url,
        concurrency=concurrency,
        samples=presharded_for_base(samples),
        eval_fn=_eval_revops_metrics,
        thinking=enable_thinking,
        extra_payload=kwargs.get("extra_payload"),
        limit=None,
        max_output_tokens=kwargs.get("max_output_tokens"),
        temperature=kwargs.get("temperature"),
    )
    result["eval_limit_plan"] = plan
    _summarize(result, limit)
    return result


def merge_shards(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """The merged result of a sharded run (`gbench --merge`): the generic merge, with the headline
    metrics re-counted over the union, so a question whose versions ran on different shards counts
    in all_three_accuracy."""
    from ...merge import generic_merge
    merged = generic_merge(EVAL_NAME, results)
    _summarize(merged, merged.get("eval_limit") or (merged.get("run_shape") or {}).get("eval_limit"))
    unreconciled = merged.get("merge_unreconciled_fields")
    if isinstance(unreconciled, dict):
        unreconciled.pop("headline_metrics", None)
        if not unreconciled:
            merged.pop("merge_unreconciled_fields")
    return merged
