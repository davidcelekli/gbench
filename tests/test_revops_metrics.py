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
    body = _tables(row)[0][1]
    metric = row["metric"]
    if metric == "win_rate":
        won, lost = (sum(b[1] == s for b in body) for s in ("Won", "Lost"))
        return won / (won + lost) * 100
    if metric in ("net_revenue_retention", "gross_revenue_retention"):
        base_rows = [(float(b[1]), float(b[2])) for b in body if float(b[1]) > 0]
        end = sum(e if metric.startswith("net") or e < s else s for s, e in base_rows)
        return end / sum(s for s, _ in base_rows) * 100
    if metric == "pipeline_coverage":
        left = _stated(row, "Quota Q3 2026") - sum(float(b[2]) for b in body if b[1] == "Won")
        return sum(float(b[2]) for b in body if b[1] == "Open") / left
    if metric == "arr":
        return sum(float(b[1]) * 12 for b in body if b[3] >= "2026-09-30")
    if metric == "sales_cycle":
        days = [float(b[2]) for b in body if b[1] == "Won"]
        return sum(days) / len(days)
    if metric == "cac_payback":
        profit = sum(float(b[2]) for b in body if b[1] == "New customer")
        profit *= _stated(row, "Gross margin") / 100
        return _stated(row, "Sales and marketing cost Q3 2026") / profit
    if metric == "weighted_pipeline":
        chance = {b[0]: float(b[1].rstrip("%")) / 100 for b in _tables(row)[1][1]}
        return sum(float(b[2]) * chance[b[1]] for b in body if b[1] != "Won")
    if metric == "lead_conversion":
        quarter = [b for b in body if b[0] in ("July 2026", "August 2026", "September 2026")]
        return sum(float(b[2]) for b in quarter) / sum(float(b[1]) for b in quarter) * 100
    return sum(float(b[2]) - float(b[3]) for b in body if b[1] == "Paid")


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
def test_a_trap_figure_is_told_apart_from_the_gold(row):
    gold = row["gold"]
    assert abs(gold["shortcut"] - gold["value"]) > 10 * gold["tolerance"]


@pytest.mark.parametrize("row", [r for r in ROWS if r["category"] == "missing"],
                         ids=lambda r: r["id"])
def test_a_missing_sample_cannot_be_worked_out(row):
    assert row["gold"]["value"] is None and row["gold"]["missing"]
    if row["metric"] == "arr":                    # a fee in EUR, and no rate anywhere
        assert "EUR" in _question(row) and "rate to" not in _question(row)
    elif row["metric"] == "win_rate":             # no deal of the table is lost
        assert "Lost" not in {b[1] for b in _tables(row)[0][1]}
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
FIGURE = {"value": 37.5, "shortcut": 23.08, "missing": [], "tolerance": 0.05}
MONEY = {"value": 60000.0, "shortcut": 77400.0, "missing": [], "tolerance": 0.5}
GAP = {"value": None, "shortcut": None, "missing": [["quota", "target"]], "tolerance": 0.05}


@pytest.mark.parametrize("text,gold,expected", [
    ("Answer: 37.5", FIGURE, "correct"),
    ("3 of 8 deals.\n\n**Answer: 37.50%**", FIGURE, "correct"),
    ("**Answer:** 37.5 %", FIGURE, "correct"),
    ("Answer: 37.54", FIGURE, "correct"),
    ("Answer: 37.6", FIGURE, "wrong_figure"),
    ("Answer: 23.08%", FIGURE, "shortcut"),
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
    ("cac_payback", "gross margin"),
    ("cac_payback", "monthly gross profit of the customers won in Q3 2026"),
    ("pipeline_coverage", "quota for Q3 2026"),
    ("pipeline_coverage", "part of the quota that is not won yet"),
])
def test_a_figure_worked_out_from_the_missing_one_names_it_too(metric, named):
    gold = next(r["gold"] for r in ROWS if r["id"] == f"{metric}-1-missing")
    assert rm.outcome(f"Answer: cannot be calculated, missing the {named}", gold) == "correct"


# --------------------------------------------------------------------------- #
# full runs over a fake endpoint
# --------------------------------------------------------------------------- #
ROW_OF = {_question(r): r for r in ROWS}
REFUSAL = "Answer: cannot be calculated, missing {}"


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
        return f"Answer: {row['gold']['shortcut']:.2f}"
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
    (_perfect, 100.0, (100.0, 100.0, 100.0, 100.0, 0.0, 0.0, 0.0, 0.0)),
    (_always_a_figure, 66.67, (100.0, 100.0, 0.0, 0.0, 0.0, 100.0, 0.0, 0.0)),
    (_always_refuses, 33.33, (0.0, 0.0, 100.0, 0.0, 0.0, 0.0, 100.0, 0.0)),
    (_shortcut, 33.33, (100.0, 0.0, 0.0, 0.0, 100.0, 100.0, 0.0, 0.0)),
    (lambda row: "The answer is in the table.", 0.0, (0.0,) * 7 + (100.0,)),
], ids=["perfect", "always a figure", "always refuses", "shortcut", "no answer line"])
def test_full_run(policy, accuracy, metrics, monkeypatch):
    res = _run(policy, monkeypatch)
    assert res["accuracy"] == accuracy
    names = ("plain_accuracy", "trap_accuracy", "missing_accuracy", "all_three_accuracy",
             "shortcut_rate", "invented_rate", "refused_rate", "no_answer_rate")
    assert res["headline_metrics"] == dict(zip(names, metrics))
    assert res["scoring_mode"] == "deterministic"
    assert res["leaderboard_comparable"] is False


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
