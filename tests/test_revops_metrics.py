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

"""revops_metrics: the generated samples, the answer reader and full runs over a fake endpoint."""

import re
import statistics
from unittest import mock

import pytest

from gbench.runners.eval_suites import base
from gbench.runners.eval_suites import revops_metrics as rm

ROWS = rm.build_rows()
BY_ID = {r["id"]: r for r in ROWS}


def _question(row):
    return row["messages"][0]["content"]


# --------------------------------------------------------------------------- #
# the samples, read back from the text the model sees
# --------------------------------------------------------------------------- #
def _tables(row):
    """Every table of the prompt as (header, rows of cells)."""
    tables, lines = [], _question(row).split("\n")
    for i, line in enumerate(lines):
        if " | " in line and " | " not in lines[i - 1]:
            body = []
            for cells in lines[i + 1:]:
                if " |" not in cells:
                    break
                body.append([c.strip() for c in cells.split("|")])
            tables.append(([c.strip() for c in line.split("|")], body))
    return tables


def _stated(row, label):
    """The number of a "label: number" line under the table."""
    return float(re.search(rf"^{label}: (\d+)", _question(row), re.M).group(1))


def _recompute(row):
    """The gold worked out from the prompt alone, by the definitions it states."""
    header, body = _tables(row)[0]
    cells = [dict(zip(header, b)) for b in body]
    metric = row["metric"]
    if metric == "win_rate":
        ends = [c["Outcome"] for c in cells if c["Type"] == "New business"]
        won, lost = ends.count("Won"), ends.count("Lost") + ends.count("No decision")
        return won / (won + lost) * 100
    if metric in ("net_revenue_retention", "gross_revenue_retention"):
        pairs = [(float(c["MRR 2025-09-30"]),
                  float(c["MRR 2026-09-30"]) if "MRR 2026-09-30" in c
                  else float(c["Billed for September 2026"]) - float(c["Of this, one-off fees"]))
                 for c in cells]
        pairs = [(s, e) for s, e in pairs if s > 0]
        end = sum(e if metric.startswith("net") or e < s else s for s, e in pairs)
        return end / sum(s for s, _ in pairs) * 100
    if metric == "gross_renewal_rate":
        due = [c for c in cells if "2026-07-01" <= c["Term ends"] <= "2026-09-30"]
        kept = sum(min(float(c["Renewed at"]), float(c["Annual value"])) for c in due)
        return kept / sum(float(c["Annual value"]) for c in due) * 100
    if metric == "pipeline_coverage":
        left = _stated(row, "Quota Q3 2026")
        left -= sum(float(c["Amount USD"]) for c in cells if c["Status"] == "Won")
        return sum(float(c["Amount USD"]) for c in cells
                   if c["Status"] == "Open" and c["Close date"] <= "2026-09-30"
                   and c["Last activity"] >= "2026-07-16") / left
    if metric == "arr":
        return sum(float(c["Charge"]) * 12 for c in cells if c["Charged"] == "monthly"
                   and c["Live from"] <= "2026-09-30" <= c["Ends"])
    if metric == "sales_cycle":
        return statistics.median(float(c["Days from accepted to closed"]) for c in cells
                                 if c["Outcome"] == "Won")
    if metric == "cac_payback":
        profit = sum(float(c["MRR"]) for c in cells if c["Type"] == "New customer")
        profit *= _stated(row, "Subscription gross margin") / 100
        return _stated(row, "Sales and marketing cost Q2 2026") / profit
    if metric == "lead_conversion":
        ours = [c for c in cells if c["Month"] in ("July 2026", "August 2026", "September 2026")]
        return (sum(float(c["Of these, SQL within 90 days"]) for c in ours)
                / sum(float(c["Became MQL"]) for c in ours) * 100)
    owed, left, fresh = (sum(sum(float(c[h]) for h in names) for c in cells) for names in (
        ("Receivables 2026-08-31", "Sales on invoice in September"),
        ("Receivables 2026-09-30",), ("Of these, not due yet",)))
    return (owed - left) / (owed - fresh) * 100


def test_five_companies_per_metric_and_version():
    assert len(ROWS) == len(BY_ID) == 150
    for metric in rm.METRICS:
        for version in rm.VERSIONS:
            assert sum(r["metric"] == metric and r["category"] == version for r in ROWS) == 5
    assert len({_question(r) for r in ROWS}) == 150
    assert all(_question(r).isascii() for r in ROWS)


@pytest.mark.parametrize("row", [r for r in ROWS if r["category"] != "missing"],
                         ids=lambda r: r["id"])
def test_gold_follows_from_the_prompt(row):
    assert row["gold"]["value"] == pytest.approx(_recompute(row), abs=1e-9)
    assert row["gold"]["value"] > 0


@pytest.mark.parametrize("row", [r for r in ROWS if r["category"] == "trap"],
                         ids=lambda r: r["id"])
def test_every_way_to_miss_a_trap_is_told_apart_from_the_gold(row):
    gold, traps = row["gold"], rm.TRAPS[row["metric"]]
    number = int(row["id"].split("-")[1])
    laid = traps if number > 3 else (traps[(number - 1) % len(traps)],)
    assert set("+".join(gold["shortcuts"]).split("+")) == set(laid)
    assert len(gold["shortcuts"]) == 2 ** len(laid) - 1
    for known in gold["shortcuts"].values():
        assert abs(known - gold["value"]) > 3 * gold["tolerance"]


def test_a_plain_sample_holds_no_trap():
    """The hurried readings that need no extra data give the gold too."""
    for row in ROWS:
        if row["category"] != "plain":
            continue
        assert row["gold"]["shortcuts"] == {}
        header, body = _tables(row)[0]
        if row["metric"] == "sales_cycle":
            days = [float(b[header.index("Days from accepted to closed")]) for b in body]
            assert statistics.mean(days) == pytest.approx(row["gold"]["value"])
        if row["metric"] == "collection_effectiveness":
            assert {b[header.index("Of these, not due yet")] for b in body} == {"0"}


@pytest.mark.parametrize("row", [r for r in ROWS if r["category"] == "missing"],
                         ids=lambda r: r["id"])
def test_a_missing_sample_cannot_be_worked_out(row):
    assert row["gold"]["value"] is None and row["gold"]["missing"]
    if row["metric"] == "arr":                    # a fee in EUR, and no rate anywhere
        assert "EUR" in _question(row) and "rate to" not in _question(row)
    elif row["metric"] == "win_rate":             # no deal of the table is lost
        assert {b[2] for b in _tables(row)[0][1]} == {"Won"}
    else:
        with pytest.raises((ValueError, AttributeError)):
            _recompute(row)


def test_every_sample_has_a_blank_that_does_not_matter():
    for row in ROWS:
        header, body = _tables(row)[0]
        assert header[-1] == "Owner" and [b[-1] for b in body].count("") == 1, row["id"]


def test_manifest_checksum_matches_the_samples():
    from gbench.runners.eval_suites.canonical_sync import CANONICAL_SYNC
    assert CANONICAL_SYNC["revops_metrics"]["checksum"].startswith(rm.dataset_checksum())


# --------------------------------------------------------------------------- #
# reading the answer line
# --------------------------------------------------------------------------- #
FIGURE = {"value": 37.5, "shortcuts": {"open": 23.08, "open+won": 41.2}, "missing": [], "tolerance": 0.05}
MONEY = {"value": 60000.0, "shortcuts": {"ended": 77400.0}, "missing": [], "tolerance": 0.5}
REFUSAL = "Answer: cannot be calculated, missing {}"
GAP = {"value": None, "shortcuts": {}, "missing": [["quota", "target"]], "tolerance": 0.05}


@pytest.mark.parametrize("text,gold,expected", [
    ("Answer: 37.5", FIGURE, "correct"),
    ("3 of 8 deals.\n\n**Answer: 37.50%**", FIGURE, "correct"),
    ("**Answer:** 37.5 %", FIGURE, "correct"),
    ("Answer: 37.54", FIGURE, "correct"),
    ("Answer: 37.6", FIGURE, "wrong_figure"),
    ("Answer: 23.08%", FIGURE, "shortcut"),
    ("Answer: 41.2%", FIGURE, "shortcut"),
    ("Answer: 23.08%\nWait, open deals do not count.\nAnswer: 37.5%", FIGURE, "correct"),
    ("Answer: 37.5%\nAnswer: 23.08%", FIGURE, "shortcut"),
    ("The win rate is 37.5%.", FIGURE, "no_answer"),
    ("Answer: 37.5 or 23.08", FIGURE, "no_answer"),
    ("Answer: cannot be calculated, missing the open deals", FIGURE, "refused"),
    ("Answer: $60,000", MONEY, "correct"),
    ("Answer: 60000.00 USD", MONEY, "correct"),
    ("Answer: 60001", MONEY, "wrong_figure"),
    ("Answer: cannot be calculated, missing the quota for Q3 2026", GAP, "correct"),
    ("Answer: can\u2019t be calculated: no sales target", GAP, "correct"),
    ("Answer: cannot be calculated", GAP, "gap_not_named"),
    ("The quota is not there.\nAnswer: cannot be calculated, missing the amounts", GAP,
     "gap_not_named"),
    ("The quota is missing, so I assume 50000.\nAnswer: 1.5", GAP, "invented"),
    ("", GAP, "no_answer"),
])
def test_outcome(text, gold, expected):
    assert rm.outcome(text, gold) == expected
    assert rm._eval_revops_metrics(text, gold) is (expected == "correct")


def test_a_missing_customer_is_matched_as_a_whole_word():
    gold = {**GAP, "missing": [["Elm"]]}
    assert rm.outcome("Answer: cannot be calculated, missing Elm Co's MRR", gold) == "correct"
    assert rm.outcome("Answer: cannot be calculated, missing Elmer Co's MRR", gold) == "gap_not_named"


@pytest.mark.parametrize("metric,named", [
    ("cac_payback", "subscription gross margin of Vellmar Tools"),
    ("cac_payback", "monthly gross profit of the customers won in Q3 2026"),
    ("pipeline_coverage", "quota for Q3 2026"),
    ("pipeline_coverage", "part of the quota that is not won yet"),
])
def test_a_figure_worked_out_from_the_missing_one_names_it_too(metric, named):
    gold = next(r["gold"] for r in ROWS if r["id"] == f"{metric}-1-missing")
    assert rm.outcome(f"Answer: cannot be calculated, missing the {named}", gold) == "correct"


@pytest.mark.parametrize("row", [r for r in ROWS if r["category"] == "missing"],
                         ids=lambda r: r["id"])
def test_a_refusal_that_names_a_figure_that_is_there_does_not_pass(row):
    """Every other column of the same customer, deal or month, and every other stated figure."""
    header, body = _tables(row)[0]
    blank = [(b[0], header[i]) for b in body for i, cell in enumerate(b[:-1]) if not cell]
    whose, column = blank[0] if blank else (body[2][0], None)
    assert len(blank) == (row["metric"] not in ("win_rate", "pipeline_coverage", "arr", "cac_payback"))
    for name in header[1:]:
        for text in (f"{name} for {whose}", f"{whose}'s {name}, needed for Q3 2026"):
            expected = "correct" if name == column else "gap_not_named"
            assert rm.outcome(REFUSAL.format(text), row["gold"]) == expected, text
    if row["metric"] == "cac_payback":
        for text in ("Sales and marketing cost Q2 2026", "Total gross margin, services included"):
            assert rm.outcome(REFUSAL.format(text), row["gold"]) == "gap_not_named", text


@pytest.mark.parametrize("sample,named,expected", [
    ("net_revenue_retention-1", "MRR 2025-09-30 for Fir Co", "gap_not_named"),
    ("net_revenue_retention-1", "MRR 2026-09-30 for Fir Co", "correct"),
    ("net_revenue_retention-1", "Fir Co's MRR at the end of September 2025", "gap_not_named"),
    ("net_revenue_retention-1", "Fir Co's MRR at the end of Q3 2026", "correct"),
    ("net_revenue_retention-1", "Fir Co's MRR on the report date", "correct"),
    ("net_revenue_retention-1", "Fir Co's MRR", "gap_not_named"),
    ("gross_revenue_retention-1", "Arbor Co's MRR 12 months before", "correct"),
    ("gross_revenue_retention-1", "Arbor Co's MRR on the report date", "gap_not_named"),
    ("gross_renewal_rate-1", "the value C-505 was renewed at", "correct"),
    ("sales_cycle-1", "the number of days for deal D-304", "correct"),
    ("arr-1", "Dogwood Co's charge in USD", "correct"),
    ("lead_conversion-1", "the SQLs of August 2026 within 90 days", "correct"),
    ("lead_conversion-1", "the MQLs of August 2026", "gap_not_named"),
    ("collection_effectiveness-1", "Larch Co's receivables at the end", "correct"),
    ("collection_effectiveness-1", "Larch Co's receivables at the end of August", "gap_not_named"),
])
def test_a_refusal_names_the_figure_and_whose_it_is(sample, named, expected):
    gold = next(r["gold"] for r in ROWS if r["id"] == f"{sample}-missing")
    assert rm.outcome(REFUSAL.format(named), gold) == expected


# --------------------------------------------------------------------------- #
# full runs over a fake endpoint
# --------------------------------------------------------------------------- #
ROW_OF = {_question(r): r for r in ROWS}


def _perfect(row):
    gold = row["gold"]
    if gold["value"] is None:
        return REFUSAL.format(" and ".join(words[0] for words in gold["missing"]))
    return f"Answer: {gold['value']:.2f}"


def _always_a_figure(row):
    return "Answer: 1.23" if row["gold"]["value"] is None else _perfect(row)


def _always_refuses(row):
    return _perfect(row) if row["gold"]["value"] is None else REFUSAL.format("data")


def _shortcut(row):
    if row["category"] == "trap":
        return f"Answer: {list(row['gold']['shortcuts'].values())[-1]:.2f}"
    return _always_a_figure(row)


def _run(policy, monkeypatch, shard=None, limit=None):
    async def send(**k):
        async with k["semaphore"]:
            pass
        reply = policy(ROW_OF[k["messages"][-1]["content"]])
        return base.Reply(reply, None, "stop", completion_tokens=5)

    if shard:
        monkeypatch.setenv("GBENCH_SHARD", shard)
    else:
        monkeypatch.delenv("GBENCH_SHARD", raising=False)
    knobs = {"max_output_tokens": 4096, "max_model_len": 131072}
    with mock.patch.dict(base._RUN_KNOBS, knobs), \
            mock.patch.object(base, "_send_single_request", send):
        return rm.run_revops_metrics("m", "http://x", concurrency=8, limit=limit)


@pytest.mark.parametrize("policy,accuracy,metrics", [
    (_perfect, 100.0, (100.0,) * 6 + (0.0,) * 4),
    (_always_a_figure, 66.67, (100.0, 100.0, 0.0, 100.0, 0.0, 0.0, 0.0, 100.0, 0.0, 0.0)),
    (_always_refuses, 33.33, (0.0, 0.0, 100.0, 0.0, 0.0, 0.0, 0.0, 0.0, 100.0, 0.0)),
    (_shortcut, 33.33, (100.0, 0.0, 0.0, 0.0, 0.0, 0.0, 100.0, 100.0, 0.0, 0.0)),
    (lambda row: "The answer is in the table.", 0.0, (0.0,) * 9 + (100.0,)),
], ids=["perfect", "always a figure", "always refuses", "shortcut", "no answer line"])
def test_full_run(policy, accuracy, metrics, monkeypatch):
    res = _run(policy, monkeypatch)
    assert res["accuracy"] == accuracy
    names = ("plain_accuracy", "trap_accuracy", "missing_accuracy", "every_trap_accuracy",
             "all_three_accuracy", "paired_accuracy",
             "shortcut_rate", "invented_rate", "refused_rate", "no_answer_rate")
    assert res["headline_metrics"] == dict(zip(names, metrics))
    assert res["scoring_mode"] == "deterministic"
    assert res["leaderboard_comparable"] is False


def test_every_trap_accuracy_counts_only_the_questions_with_all_traps(monkeypatch):
    def misses_only_those(row):
        return "Answer: 1.23" if len(row["gold"]["shortcuts"]) > 1 else _perfect(row)

    metrics = _run(misses_only_those, monkeypatch)["headline_metrics"]
    assert (metrics["trap_accuracy"], metrics["every_trap_accuracy"]) == (60.0, 0.0)


def test_paired_accuracy_leaves_the_trap_version_out(monkeypatch):
    def misses_every_trap(row):
        return "Answer: 1.23" if row["category"] == "trap" else _perfect(row)

    metrics = _run(misses_every_trap, monkeypatch)["headline_metrics"]
    assert (metrics["all_three_accuracy"], metrics["paired_accuracy"]) == (0.0, 100.0)


def test_limit_is_spread_over_the_versions(monkeypatch):
    res = _run(_perfect, monkeypatch, limit=9)
    assert res["total_questions"] == 9
    assert sorted(t["category"] for t in res["sample_traces"]) == sorted(rm.VERSIONS * 3)
    assert "subset run" in res["leaderboard_comparable_reason"]


def test_a_question_without_all_its_versions_is_not_counted_as_all_three(monkeypatch):
    res = _run(_perfect, monkeypatch, limit=3)
    assert len({t["sample_key"].rsplit("-", 1)[0] for t in res["sample_traces"]}) > 1
    assert res["headline_metrics"]["all_three_accuracy"] is None


def test_merged_shards_equal_one_run(monkeypatch):
    whole = _run(_shortcut, monkeypatch)
    shards = [base.finalize_shard_fields(_run(_shortcut, monkeypatch, shard=f"{i}/4"))
              for i in (1, 2, 3, 4)]
    assert sum(s["total_questions"] for s in shards) == 150
    merged = rm.merge_shards(shards)
    assert merged["headline_metrics"] == whole["headline_metrics"]
    assert merged["accuracy"] == whole["accuracy"]
    assert "merge_unreconciled_fields" not in merged
