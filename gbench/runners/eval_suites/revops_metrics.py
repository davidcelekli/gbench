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

Ten revenue metrics (win rate, net and gross revenue retention, gross renewal rate, pipeline
coverage, ARR, sales cycle, CAC payback, lead conversion, collection effectiveness), each for five
invented companies, each in three versions of one question:

* `plain`: the obvious calculation over the table is right.
* `trap`: the data also holds what the definition leaves out. Questions 1 to 3 of a metric hold
  one trap each, questions 4 and 5 all traps of the metric at once. The figure for every way to
  miss one or more of them is known.
* `missing`: a figure the definition needs is blank or not there. No number is right; the reply
  must say that it cannot be calculated and name what is missing.

The definitions and the traps follow the metric pages of an open RevOps wiki and the calculation
rules of the skills beside it (MIT); docs/evals/revops_metrics.md maps each one. Every prompt
carries all ten definitions, so the gold does not depend on a house convention, and every table
has a blank cell that does not matter, so a blank alone is no reason to refuse. A model that
always computes fails `missing`; one that always refuses fails `plain` and `trap`.

All rows are generated in this file (150 samples, no download) and all companies and figures are
invented. Scoring is deterministic and reads only the last "Answer:" line; no judge model is used.

Sampling: follows gbench's temperature policy (override globally with --temperature or per suite
with GBENCH_REVOPS_METRICS_TEMPERATURE)."""

import hashlib
import json
import re
from itertools import combinations
from typing import AbstractSet, Any, Callable, Dict, List, Optional, Tuple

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
    "win_rate": (
        "Win rate",
        "of the new-business deals closed in the period: deals won divided by all that were won, "
        "lost or ended in no decision, by number of deals, in percent. Duplicates and test "
        "records are not deals"),
    "net_revenue_retention": (
        "Net revenue retention",
        "for the customers that had monthly recurring revenue (MRR) 12 months before the report "
        "date: their total MRR on the report date divided by their total MRR 12 months before, in "
        "percent. One-off fees are not MRR"),
    "gross_revenue_retention": (
        "Gross revenue retention",
        "the same customers and the same division, but each customer's MRR on the report date "
        "counts only up to its MRR 12 months before, in percent"),
    "gross_renewal_rate": (
        "Gross renewal rate",
        "of the contracts whose term ends in the period: the annual value they were renewed at, "
        "each counted only up to its old annual value, divided by their old annual value, in "
        "percent"),
    "pipeline_coverage": (
        "Pipeline coverage",
        "on the snapshot date: amount of the open deals with a close date in the period, without "
        "the deals that had no activity in the 30 days before the snapshot, divided by the part "
        "of the period's quota that is not won yet, as a multiple (1.5 means one and a half "
        "times)"),
    "arr": (
        "ARR",
        "12 times the monthly charge of every subscription that is live on the report date, in "
        "USD. Charges that are billed once are not recurring"),
    "sales_cycle": (
        "Sales cycle",
        "median number of days from the acceptance of a deal by sales to its close, over the "
        "deals won in the period, in days"),
    "cac_payback": (
        "CAC payback",
        "sales and marketing cost of the quarter before the period, divided by the monthly gross "
        "profit of the new customers won in the period (their MRR times the subscription gross "
        "margin), in months"),
    "lead_conversion": (
        "Lead conversion",
        "of the leads that became marketing qualified (MQL) in the period, the share that became "
        "sales qualified (SQL) within 90 days of that, in percent"),
    "collection_effectiveness": (
        "Collection effectiveness",
        "for the last month of the period: receivables at the start plus sales on invoice minus "
        "all receivables at the end, divided by receivables at the start plus sales on invoice "
        "minus only the receivables at the end that are not due yet, in percent"),
}
METRICS = tuple(DEFINITIONS)
#: What the definition leaves out or asks for, and a hurried reader misses.
TRAPS = {
    "win_rate": ("no_decision", "not_deals", "renewals"),
    "net_revenue_retention": ("joined", "one_off"),
    "gross_revenue_retention": ("expansion", "joined"),
    "gross_renewal_rate": ("not_due", "uplift"),
    "pipeline_coverage": ("won", "stale", "next_quarter"),
    "arr": ("ended", "not_live", "one_off"),
    "sales_cycle": ("average", "created", "lost"),
    "cac_payback": ("same_quarter", "expansion", "total_margin"),
    "lead_conversion": ("late", "by_month", "earlier"),
    "collection_effectiveness": ("not_due", "card_sales"),
}
#: How far a stated figure may be from the gold: one decimal is enough for a rate, whole dollars
#: for money.
TOLERANCE = {m: 0.5 if m == "arr" else 0.05 for m in METRICS}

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


def _table(title: str, header: List[str], rows: List[List[Any]], key: str) -> str:
    """A table as a CRM export pastes it, in an order fixed by `key`, so that what must not count
    is not always last. None is a blank cell; the owner column always has one that does not
    matter."""
    rows = sorted(rows, key=lambda r: hashlib.sha256(f"{key}/{r[0]}".encode("ascii")).hexdigest())
    blank = _pick(f"{key}/blank", 0, len(rows) - 1)
    lines = [title, " | ".join(header + ["Owner"])]
    for i, row in enumerate(rows):
        owner = "" if i == blank else OWNERS[i % len(OWNERS)]
        lines.append(" | ".join(["" if c is None else str(c) for c in row] + [owner]))
    return "\n".join(lines)


# Each builder gets the traps to lay and whether to leave a gap. It returns the data as text, the
# calculation as a function of the traps a reader misses (none missed gives the gold), and, for a
# gap, the alternatives of which the reply must name one, for each thing it must name: whose
# figure it is and which one, as the same customer or deal has others that are there.
Calculation = Callable[[AbstractSet[str]], float]
Built = Tuple[str, Calculation, List[List[str]]]


def _win_rate(key: str, traps: AbstractSet[str], gap: bool) -> Built:
    won, lost = _pick(f"{key}/won", 3, 6), _pick(f"{key}/lost", 4, 7)
    none = _pick(f"{key}/none", 4, 5) if "no_decision" in traps else 0
    junk = _pick(f"{key}/junk", 2, 3) if "not_deals" in traps else 0
    renewed = _pick(f"{key}/renewed", 3, 5) if "renewals" in traps else 0
    kinds = ([("New business", "Won")] * won + [("New business", "Lost")] * (0 if gap else lost)
             + [("New business", "No decision")] * none
             + [("New business", ("Duplicate", "Test record")[i % 2]) for i in range(junk)]
             + [("Renewal", "Won")] * renewed)
    text = _table("Deals closed in Q3 2026", ["Deal", "Type", "Outcome"],
                  [[f"D-{101 + i}", *kind] for i, kind in enumerate(kinds)], key)
    if gap:
        text += "\n\nNote: lost deals are kept in another system and are not in this export."

    def figure(missed: AbstractSet[str]) -> float:
        wins = won + (renewed if "renewals" in missed else 0)
        rest = lost + (0 if "no_decision" in missed else none) + (junk if "not_deals" in missed else 0)
        return 100.0 * wins / (wins + rest)
    return text, figure, [["lost", "losses"]]


def _customers(key: str, count: int) -> List[str]:
    names = ("Arbor", "Birch", "Cedar", "Dogwood", "Elm", "Fir", "Ginkgo", "Hazel", "Ivy",
             "Juniper", "Larch", "Maple")
    first = _pick(f"{key}/names", 0, len(names) - 1)
    return [f"{names[(first + i) % len(names)]} Co" for i in range(count)]


def _retention(key: str, traps: AbstractSet[str], gap: bool, gross: bool) -> Built:
    names = _customers(key, 8)
    rows: List[List[Any]] = []          # customer, MRR a year ago, MRR now, one-off fee now
    for i, name in enumerate(names[:6]):
        start = _pick(f"{key}/start{i}", 400, 1800, 100)
        end = start
        if i == 0:
            end = 0
        elif i == 1:
            end = start - 100 * _pick(f"{key}/less", 1, 3)
        elif i in (2, 3) and (not gross or "expansion" in traps):
            end = start + 100 * _pick(f"{key}/up{i}", 3, 7)
        rows.append([name, start, end, 0])
    if "joined" in traps:
        rows += [[name, 0, _pick(f"{key}/new{i}", 500, 1500, 100), 0]
                 for i, name in enumerate(names[6:])]
    if "one_off" in traps:
        for i in (2, 4):
            rows[i][3] = _pick(f"{key}/fee{i}", 300, 900, 100)

    def figure(missed: AbstractSet[str]) -> float:
        end = 0
        for _, start, now, fee in rows:
            if start or "joined" in missed:
                capped = gross and start and "expansion" not in missed
                end += (min(start, now) if capped else now) + (fee if "one_off" in missed else 0)
        return 100.0 * end / sum(r[1] for r in rows)

    shown = [[n, start, now + fee, fee] if "one_off" in traps else [n, start, now]
             for n, start, now, fee in rows]
    header = ["Customer", "MRR 2025-09-30", "MRR 2026-09-30"]
    if "one_off" in traps:
        header[2:] = ["Billed for September 2026", "Of this, one-off fees"]
    if gap:
        shown[4][1 if gross else 2] = None
    when = (["2025", "12 months before", "12 months earlier", "12 months ago", "a year before",
             "a year earlier", "a year ago", "start", "starting", "beginning"] if gross else
            ["2026", "report date", "end", "ending", "current"])
    return _table("Customers, in USD", header, shown, key), figure, [[names[4].split()[0]], when]


def _gross_renewal_rate(key: str, traps: AbstractSet[str], gap: bool) -> Built:
    rows: List[List[Any]] = []
    for i in range(6):
        old = _pick(f"{key}/value{i}", 6000, 30000, 1000)
        new = old
        if i == 0:
            new = 0
        elif i == 1:
            new = old - 1000 * _pick(f"{key}/down", 1, 4)
        elif i in (2, 3) and "uplift" in traps:
            new = old + 1000 * _pick(f"{key}/up{i}", 2, 6)
        rows.append([f"C-{501 + i}", "2026-0%d-28" % (7 + i % 3), old, new])
    due = list(rows)
    later = ([[f"C-{507 + i}", "2027-0%d-28" % _pick(f"{key}/end{i}", 2, 9),
               _pick(f"{key}/later{i}", 10000, 30000, 1000), "not due"] for i in range(3)]
             if "not_due" in traps else [])

    def figure(missed: AbstractSet[str]) -> float:
        kept = sum(new if "uplift" in missed else min(old, new) for _, _, old, new in due)
        base = sum(r[2] for r in due + (later if "not_due" in missed else []))
        return 100.0 * kept / base

    shown = [list(r) for r in rows + later]
    if gap:
        shown[4][3] = None
    text = _table("Contracts, annual value in USD",
                  ["Contract", "Term ends", "Annual value", "Renewed at"], shown, key)
    return (text + "\n\nRenewed at 0 means that the contract ended without a renewal.", figure,
            [[rows[4][0]], ["renewed", "renewal", "renew"]])


def _pipeline_coverage(key: str, traps: AbstractSet[str], gap: bool) -> Built:
    groups = [("open", _pick(f"{key}/open", 4, 6))]
    groups += [(trap, 2) for trap in ("won", "stale", "next_quarter") if trap in traps]
    rows: List[List[Any]] = []
    total = {"open": 0, "won": 0, "stale": 0, "next_quarter": 0}
    for group, count in groups:
        for _ in range(count):
            i = len(rows)
            amount = _pick(f"{key}/amount{i}", 4000, 30000, 1000)
            total[group] += amount
            day = _pick(f"{key}/day{i}", 10, 28)
            close = {"won": f"2026-07-{day}", "next_quarter": f"2026-11-{day}"}.get(
                group, f"2026-09-{day}")
            active = {"won": f"2026-07-{day}", "stale": f"2026-05-{day}"}.get(
                group, "2026-08-%02d" % _pick(f"{key}/active{i}", 3, 14))
            rows.append([f"D-{201 + i}", "Won" if group == "won" else "Open", close, active, amount])
    left = _pick(f"{key}/to_go", 25000, 45000, 5000)

    def figure(missed: AbstractSet[str]) -> float:
        pipeline = total["open"] + sum(total[t] for t in ("stale", "next_quarter") if t in missed)
        return pipeline / (left + (total["won"] if "won" in missed else 0))

    text = _table("Deals, snapshot of 2026-08-15",
                  ["Deal", "Status", "Close date", "Last activity", "Amount USD"], rows, key)
    quota = "not entered yet" if gap else f"{left + total['won']} USD"
    return text + f"\n\nQuota Q3 2026: {quota}", figure, [["quota", "target"]]


def _arr(key: str, traps: AbstractSet[str], gap: bool) -> Built:
    names = _customers(key, 11)
    groups = ["live"] * 5 + [t for t in ("ended", "not_live", "one_off") if t in traps
                             for _ in range(2)]
    rows: List[List[Any]] = []
    total = {"live": 0, "ended": 0, "not_live": 0, "one_off": 0}
    for i, group in enumerate(groups):
        charge = _pick(f"{key}/charge{i}", 200, 1500, 50)
        total[group] += charge
        rows.append([names[i], "once" if group == "one_off" else "monthly", charge, "USD",
                     "2026-11-01" if group == "not_live"
                     else "2025-%02d-01" % _pick(f"{key}/from{i}", 10, 12),
                     "2026-0%d-31" % (7 + i % 2) if group == "ended"
                     else "2027-%02d-30" % _pick(f"{key}/end{i}", 11, 12)])
    if gap:
        rows[2][3] = "EUR"

    def figure(missed: AbstractSet[str]) -> float:
        return 12.0 * (total["live"] + sum(total[t] for t in missed))

    text = _table("Signed contracts",
                  ["Customer", "Charged", "Charge", "Currency", "Live from", "Ends"], rows, key)
    return text, figure, [["exchange", "conversion", "FX", "EUR", "euro", "USD", "dollar"]]


def _sales_cycle(key: str, traps: AbstractSet[str], gap: bool) -> Built:
    middle = _pick(f"{key}/middle", 40, 60)
    near, far = _pick(f"{key}/near", 3, 8), _pick(f"{key}/far", 12, 20)
    # evenly spread, so the average is the median too, unless one deal took very long
    days = [middle - far, middle - near, middle, middle + near,
            middle + (_pick(f"{key}/tail", 90, 160) if "average" in traps else far)]
    lost = ([middle + _pick(f"{key}/lost{i}", 60, 120) for i in range(3)] if "lost" in traps else [])
    rows: List[List[Any]] = []
    for i, accepted in enumerate(days + lost):
        created = accepted + _pick(f"{key}/before{i}", 8, 30)
        rows.append([f"D-{301 + i}", "Won" if i < len(days) else "Lost", created, accepted])

    def figure(missed: AbstractSet[str]) -> float:
        chosen = rows if "lost" in missed else rows[:len(days)]
        values = sorted(r[2 if "created" in missed else 3] for r in chosen)
        if "average" in missed:
            return sum(values) / len(values)
        half = len(values) // 2
        return (values[half] + values[-half - 1]) / 2.0

    shown = [list(r) for r in rows]
    if gap:
        shown[3][3] = None
    header = ["Deal", "Outcome", "Days from created to closed", "Days from accepted to closed"]
    if "created" not in traps:
        header.pop(2)
        for row in shown:
            row.pop(2)
    return _table("Deals closed in Q3 2026", header, shown, key), figure, [
        [rows[3][0]], ["day", "accepted", "acceptance", "cycle", "length", "duration"]]


def _cac_payback(key: str, traps: AbstractSet[str], gap: bool) -> Built:
    names = _customers(key, 8)
    rows = [[n, "New customer", _pick(f"{key}/mrr{i}", 400, 1600, 100)]
            for i, n in enumerate(names[:5])]
    new = sum(r[2] for r in rows)
    grown = [[n, "Expansion of a customer", _pick(f"{key}/more{i}", 500, 1500, 100)]
             for i, n in enumerate(names[5:])] if "expansion" in traps else []
    margin = _pick(f"{key}/margin", 75, 85, 5)
    total_margin = margin - _pick(f"{key}/services", 10, 25, 5)
    before = _pick(f"{key}/cost", 30000, 60000, 5000)
    now = before + _pick(f"{key}/growth", 10000, 30000, 5000)
    text = _table("MRR won in Q3 2026, in USD", ["Customer", "Type", "MRR"], rows + grown, key)
    text += f"\n\nSales and marketing cost Q2 2026: {before} USD"
    if "same_quarter" in traps:
        text += f"\nSales and marketing cost Q3 2026: {now} USD"
    if not gap:
        text += f"\nSubscription gross margin: {margin}%"
    if gap or "total_margin" in traps:
        text += f"\nTotal gross margin, services included: {total_margin}%"

    def figure(missed: AbstractSet[str]) -> float:
        mrr = new + (sum(r[2] for r in grown) if "expansion" in missed else 0)
        share = total_margin if "total_margin" in missed else margin
        return (now if "same_quarter" in missed else before) / (mrr * share / 100.0)
    return text, figure, [["subscription", "margin", "gross profit"]]


def _lead_conversion(key: str, traps: AbstractSet[str], gap: bool) -> Built:
    months = (["May", "June"] if "earlier" in traps else []) + ["July", "August", "September"]
    rows: List[List[Any]] = []          # month, MQLs, SQL in 90 days, SQL later, SQLs recorded
    for month in months:
        early = month in ("May", "June")
        leads = _pick(f"{key}/leads{month}", 80, 200, 10)
        share = _pick(f"{key}/share{month}", 40, 60, 10) if early else _pick(
            f"{key}/share{month}", 10, 25, 5)
        rows.append([f"{month} 2026", leads, leads * share // 100,
                     _pick(f"{key}/late{month}", 4, 12), _pick(f"{key}/recorded{month}", 32, 60)])

    def figure(missed: AbstractSet[str]) -> float:
        ours = rows if "earlier" in missed else rows[-3:]
        converted = sum(r[4] if "by_month" in missed else r[2] + (r[3] if "late" in missed else 0)
                        for r in ours)
        return 100.0 * converted / sum(r[1] for r in ours)

    shown = [list(r) for r in rows]
    if gap:
        shown[1][2] = None
    header = ["Month", "Became MQL", "Of these, SQL within 90 days", "Of these, SQL later",
              "SQLs recorded in the month, whenever they became MQL"]
    keep = [0, 1, 2] + [3] * ("late" in traps) + [4] * ("by_month" in traps)
    return (_table("Leads by month, exported on 2027-01-15", [header[i] for i in keep],
                   [[r[i] for i in keep] for r in shown], key), figure,
            [["August"], ["SQL", "sales qualified", "90 days", "conversion", "converted"]])


def _collection_effectiveness(key: str, traps: AbstractSet[str], gap: bool) -> Built:
    names = _customers(key, 5)
    rows: List[List[Any]] = []          # customer, start, invoiced, end, of it not due, by card
    for i, name in enumerate(names):
        start, invoiced = (_pick(f"{key}/{w}{i}", 2000, 9000, 500) for w in ("start", "invoiced"))
        overdue = _pick(f"{key}/overdue{i}", 500, 1500, 500)
        fresh = _pick(f"{key}/fresh{i}", 500, 1500, 500) if "not_due" in traps else 0
        rows.append([name, start, invoiced, overdue + fresh, fresh,
                     _pick(f"{key}/card{i}", 1000, 4000, 500)])

    def figure(missed: AbstractSet[str]) -> float:
        start, invoiced, end, fresh, card = (sum(r[c] for r in rows) for c in range(1, 6))
        owed = start + invoiced + (card if "card_sales" in missed else 0)
        return 100.0 * (owed - end) / (owed - (0 if "not_due" in missed else fresh))

    shown = [list(r) for r in rows]
    if gap:
        shown[3][3] = None
    header = ["Customer", "Receivables 2026-08-31", "Sales on invoice in September",
              "Receivables 2026-09-30", "Of these, not due yet",
              "Card sales in September, paid at once"]
    if "card_sales" not in traps:
        header.pop()
        for row in shown:
            row.pop()
    return _table("Receivables, in USD", header, shown, key), figure, [
        [names[3].split()[0]], ["2026-09-30", "September 30", "30 September", "end", "ending",
                                "closing"]]


_BUILDERS: Dict[str, Callable[[str, AbstractSet[str], bool], Built]] = {
    "win_rate": _win_rate,
    "net_revenue_retention": lambda key, traps, gap: _retention(key, traps, gap, gross=False),
    "gross_revenue_retention": lambda key, traps, gap: _retention(key, traps, gap, gross=True),
    "gross_renewal_rate": _gross_renewal_rate,
    "pipeline_coverage": _pipeline_coverage,
    "arr": _arr,
    "sales_cycle": _sales_cycle,
    "cac_payback": _cac_payback,
    "lead_conversion": _lead_conversion,
    "collection_effectiveness": _collection_effectiveness,
}


def _traps_of(metric: str, number: int) -> Tuple[str, ...]:
    """The traps of a metric's question: one each for 1 to 3, all of them for 4 and 5."""
    traps = TRAPS[metric]
    return traps if number > 3 else (traps[(number - 1) % len(traps)],)


def build_rows() -> List[Dict[str, Any]]:
    """The 150 samples (10 metrics x 5 companies x 3 versions) as plain dicts."""
    sheet = "\n".join(f"- {name}: {text}." for name, text in DEFINITIONS.values())
    rows: List[Dict[str, Any]] = []
    for metric in METRICS:
        for number, company in enumerate(COMPANIES, 1):
            for version in VERSIONS:
                traps = _traps_of(metric, number) if version == "trap" else ()
                gap = version == "missing"
                data, figure, missing = _BUILDERS[metric](f"{metric}/{number}", frozenset(traps), gap)
                missed = [c for size in range(1, len(traps) + 1) for c in combinations(traps, size)]
                question = (f"{company} reports on Q3 2026 (2026-07-01 to 2026-09-30). The report "
                            f"date is 2026-09-30.\n\nDefinitions:\n{sheet}\n\n{data}\n\n"
                            f"What is the {DEFINITIONS[metric][0]} of {company} for Q3 2026?\n\n"
                            f"{INSTRUCTIONS}")
                rows.append({
                    "id": f"{metric}-{number}-{version}", "category": version, "metric": metric,
                    "messages": [{"role": "user", "content": question}],
                    "gold": {"value": None if gap else figure(frozenset()),
                             "shortcuts": {"+".join(c): figure(frozenset(c)) for c in missed},
                             "missing": missing if gap else [], "tolerance": TOLERANCE[metric]},
                })
    return rows


def dataset_checksum() -> str:
    """sha256 of the canonical JSON of every sample (the data pin)."""
    blob = json.dumps(build_rows(), sort_keys=True, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(blob.encode("utf-8")).hexdigest()


_ANSWER_RE = re.compile(r"\banswer\b[\s*_]*:[ \t*_]*(.*)", re.IGNORECASE)
# Names of what is there, or of the question itself, that hold a word of a missing figure.
_GIVEN_RE = re.compile(r"\bQ3 2026\b|\btotal gross margin\b|\bend of (?:August|\w+ 2025)\b",
                       re.IGNORECASE)
_REFUSES_RE = re.compile(
    r"\b(?:cannot|can not|can't|could not|unable|insufficient|not possible|not enough|"
    r"not (?:be )?(?:calculated|computed|determined))\b", re.IGNORECASE)


def outcome(text: str, gold: Dict[str, Any]) -> str:
    """How the reply's last "Answer:" line answers the sample.

    `correct`; for a sample that has a figure: `shortcut` (the known figure for missing one or
    more traps), `wrong_figure` or `refused`; for one that has none: `invented` (a figure all the
    same) or `gap_not_named` (refuses without naming which figure is missing, and whose);
    `no_answer` for either when the line is absent or holds neither one number nor a refusal.
    """
    lines = _ANSWER_RE.findall(str(text or "").replace("\u2019", "'"))
    if not lines:
        return "no_answer"
    line = lines[-1].strip()
    if _REFUSES_RE.search(line):
        if gold["value"] is not None:
            return "refused"
        line = _GIVEN_RE.sub(" ", line)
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
    if any(abs(figure - known) <= gold["tolerance"] for known in gold["shortcuts"].values()):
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
    every_trap: List[bool] = []         # the questions that hold all traps of their metric
    for t in result.get("sample_traces") or []:
        if t.get("harness_error") or t.get("scoring_excluded"):
            continue
        t["outcome"] = outcome(strip_thinking_tags(t.get("response_text") or ""), t["gold_answer"])
        outcomes[t["category"]].append(t["outcome"])
        question = str(t.get("sample_key") or "").rsplit("-", 1)[0]
        questions.setdefault((question, t.get("attempt_idx", 0)), {})[t["category"]] = (
            t["outcome"] == "correct")
        if len(t["gold_answer"]["shortcuts"]) > 1:
            every_trap.append(t["outcome"] == "correct")
    complete = [v for v in questions.values() if len(v) == len(VERSIONS)]
    pairs = [v["plain"] and v["missing"] for v in questions.values()
             if "plain" in v and "missing" in v]
    figures = outcomes["plain"] + outcomes["trap"]
    result["headline_metrics"] = {
        **{f"{v}_accuracy": _share(outcomes[v].count("correct"), len(outcomes[v]))
           for v in VERSIONS},
        "every_trap_accuracy": _share(sum(every_trap), len(every_trap)),
        "all_three_accuracy": _share(sum(all(v.values()) for v in complete), len(complete)),
        "paired_accuracy": _share(sum(pairs), len(pairs)),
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
