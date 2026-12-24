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

"""The 95% interval of one suite score (gbench/score_interval.py).

* the Wilson interval, against values worked out by hand and against the
  equation it solves;
* which results get one, on results the evals runner itself built (only the
  model's HTTP reply is replaced);
* the summary and eval_summary.csv: the interval is added, nothing else moves."""

import copy
import csv
import json
import math
import re

import pytest

from gbench import cli
from gbench.core.config import BenchmarkConfig
from gbench.core.models import ModelConfig, ModelFormat
from gbench.merge import generic_merge
from gbench.runners import evals as E
from gbench.runners.eval_suites import SUITES, base
from gbench.runners.eval_suites import simpleqa_verified as sv
from gbench.score_interval import (
    INDEPENDENT_SUITES,
    score_interval,
    wilson_interval,
)
from gbench.utils.log_manager import LogManager

Z = 1.959963984540054


# --------------------------------------------------------------------------- #
# The interval
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("correct, n, low, high", [
    # z^2 = 3.8415: centre (16 + 1.9207) / 23.8415 = 0.75166,
    # half = 1.96 * sqrt(16 * 4 / 20 + 0.96036) / 23.8415 = 0.16768
    (16, 20, 0.58398, 0.91934),
    (4, 20, 0.08066, 0.41602),               # its mirror image
    (1600, 2000, 0.78190, 0.81695),
    (0, 20, 0.0, 3.8415 / 23.8415),          # 0 of n: z^2 / (n + z^2)
    (20, 20, 20 / 23.8415, 1.0),             # n of n: n / (n + z^2)
    (1, 1, 1 / 4.8415, 1.0),
])
def test_the_interval_against_values_worked_out_by_hand(correct, n, low, high):
    assert wilson_interval(correct, n) == pytest.approx((low, high), abs=2e-5)


def test_no_question_has_no_interval():
    assert wilson_interval(0, 0) is None


def test_each_bound_solves_the_score_equation():
    # The bounds are the p at which the observed share is exactly z standard
    # errors away: (k/n - p)^2 = z^2 * p * (1 - p) / n.
    for n in (1, 2, 7, 20, 333, 4000):
        for k in {0, 1, n // 3, n // 2, n - 1, n}:
            low, high = wilson_interval(k, n)
            assert 0.0 <= low <= k / n <= high <= 1.0 and low < high
            for p in (low, high):
                assert (k / n - p) ** 2 == pytest.approx(
                    Z**2 * p * (1 - p) / n, abs=1e-12)
    assert wilson_interval(0, 7)[0] == 0.0 and wilson_interval(7, 7)[1] == 1.0


def test_it_covers_the_true_share_about_95_percent_of_the_time():
    # Exact coverage at n = 50, averaged over true shares: no simulation.
    n, shares = 50, [i / 100 for i in range(5, 96)]
    bounds = [wilson_interval(k, n) for k in range(n + 1)]
    covered = [sum(math.comb(n, k) * p**k * (1 - p) ** (n - k)
                   for k in range(n + 1) if bounds[k][0] <= p <= bounds[k][1])
               for p in shares]
    assert sum(covered) / len(covered) == pytest.approx(0.95, abs=0.01)


# --------------------------------------------------------------------------- #
# Which results have one
# --------------------------------------------------------------------------- #
class _Log:
    def __init__(self, root):
        self.results_dir = self.base_dir = root

    def save_result(self, path, data):
        from gbench.utils.log_manager import write_redacted_json
        write_redacted_json(path, data)


@pytest.fixture
def run(tmp_path, monkeypatch):
    """run(wrong=..., dead=...) -> the result of one custom_jsonl run of 20
    questions: `wrong` ones get a wrong answer, `dead` ones no reply."""
    monkeypatch.setattr(E, "_server_max_model_len", lambda url: 32768)
    monkeypatch.setattr(E, "_resolve_remote_model_id", lambda url, q: "org/m")

    def _run(wrong=(), dead=(), rows=range(20), **config):
        data = tmp_path / "q.jsonl"
        data.write_text("".join(json.dumps(
            {"question": f"q{i} = ?", "answer": 1000 + i,
             "eval_type": "numeric"}) + "\n" for i in rows))

        async def reply(**kw):
            i = int(re.match(r"q(\d+)", kw["messages"][-1]["content"])[1])
            if i in dead:
                return base.Reply(None, None, error="connection refused")
            return base.Reply(f"The answer is {0 if i in wrong else 1000 + i}.",
                              None, "stop", completion_tokens=5)

        monkeypatch.setattr(base, "_send_single_request", reply)
        cfg = BenchmarkConfig(eval_custom_jsonl=data, tokenizer="t",
                              remote_endpoint="http://127.0.0.1:8000/v1",
                              **config)
        cfg.log_manager = _Log(tmp_path)
        model = ModelConfig(name="org/m", short_name="m", hf_model_id="org/m")
        [result] = E.EvalsBenchmarkRunner(cfg).run(model, ModelFormat.REMOTE)
        assert result["eval_name"] == "custom_jsonl"
        return result
    return _run


def test_a_run_of_20_questions(run):
    result = run(wrong=range(4))
    before = copy.deepcopy(result)
    ci = score_interval(result)
    assert result["accuracy"] == 80.0 and (ci.correct, ci.scored) == (16, 20)
    assert (ci.low, ci.high) == pytest.approx((58.398, 91.934), abs=1e-3)
    assert result == before


def test_questions_left_unscored_are_not_in_the_denominator(run):
    # 5 requests got no reply: the headline is 12 of 15, not 12 of 20.
    result = run(wrong=range(3), dead=range(15, 20))
    assert result["accuracy"] == 80.0
    ci = score_interval(result)
    assert (ci.correct, ci.scored) == (12, 15)
    assert (ci.low, ci.high) == pytest.approx(
        [100 * x for x in wilson_interval(12, 15)])


def test_repeated_questions_are_not_independent(run):
    repeated = run(wrong=range(4), attempt_count=4)
    assert repeated["accuracy"] == 80.0 and repeated["total_questions"] == 80
    assert score_interval(repeated) is None
    # the same row twice in the file
    assert score_interval(run(rows=[*range(19), 0])) is None


def test_a_run_with_no_score_has_none(run):
    assert score_interval(run(dead=range(20))) is None


@pytest.mark.parametrize("change", [
    {"eval_name": "mmlu"},                      # not in the reviewed list
    {"eval_name": "my_plugin"},
    {"accuracy": 70.0},                         # a macro average, a mean ...
    {"accuracy": None},
    {"accuracy": float("nan")},                 # compares false with any limit
    {"correct_answers": 15},
    {"effective_n": 5},
    {"higher_is_better": False},
    {"low_diversity": True},
    {"smoke": True},
    {"failed": True},
    {"shard": "1/2"},
    {"sample_traces": None},
    {"sample_traces": []},
], ids=lambda c: "-".join(f"{k}={v}" for k, v in c.items()))
def test_no_interval_where_the_headline_is_not_such_a_share(run, change):
    result = run(wrong=range(4))
    assert score_interval(result) is not None
    assert score_interval({**result, **change}) is None


def test_a_graded_score_has_none(run):
    result = run(wrong=range(4))
    # half a point each for a wrong and a right one: still 16 of 20 in sum
    for i in (0, 10):
        result["sample_traces"][i]["is_correct"] = 0.5
    assert score_interval(result) is None


def test_merged_shards_are_counted_over_the_union(run):
    whole = run(wrong=range(4))
    shards = []
    for i in (0, 1):
        traces = whole["sample_traces"][i::2]
        right = sum(t["is_correct"] for t in traces)
        shards.append({**whole, "shard": f"{i + 1}/2", "sample_traces": traces,
                       "total_questions": 10, "correct_answers": right,
                       "accuracy": right * 10.0})
        assert score_interval(shards[-1]) is None
    merged = generic_merge("custom_jsonl", shards)
    merged.pop("shard", None)                    # as merge_runs does
    assert score_interval(merged) == score_interval(whole)


def test_a_built_in_suites_own_result(monkeypatch):
    """simpleqa_verified as its runner builds it: 4 graded, 1 judge outage."""
    async def reply(**kw):
        return base.Reply("An answer.", None, "stop", completion_tokens=2)

    async def judge(traces):
        for i, t in enumerate(traces):
            t["judge_grade"] = ("CORRECT", "CORRECT", "INCORRECT",
                                "NOT_ATTEMPTED", "JUDGE_OUTAGE")[i]
            t["simpleqa_grade"] = t["judge_grade"]
            t["is_correct"] = t["judge_grade"] == "CORRECT"
        return traces

    monkeypatch.setattr(sv, "gemini_required_skip", lambda *a, **k: None)
    monkeypatch.setattr(sv, "_load_simpleqa_verified_samples", lambda limit: [
        ([{"role": "user", "content": f"q{i}"}], "a", {"category": "c"})
        for i in range(5)])
    monkeypatch.setattr(sv, "_async_judge_simpleqa", judge)
    monkeypatch.setattr(base, "_send_single_request", reply)
    result = sv.run_simpleqa_verified("m", "http://127.0.0.1:8000/v1", 1)
    ci = score_interval(result)
    assert result["accuracy"] == 50.0 and (ci.correct, ci.scored) == (2, 4)


def test_every_listed_suite_exists_and_none_has_an_interval_of_its_own():
    assert INDEPENDENT_SUITES - {"custom_jsonl"} <= set(SUITES)
    assert not INDEPENDENT_SUITES & {"humanitys_last_exam", "hle_diamond",
                                     "deepsearch_qa"}


# --------------------------------------------------------------------------- #
# The summary
# --------------------------------------------------------------------------- #
def _summary(results, out, capsys):
    cfg = BenchmarkConfig()
    cfg.log_manager = LogManager(base_dir=out)
    capsys.readouterr()
    cli.print_results_summary(copy.deepcopy(results), cfg)
    [path] = out.rglob("eval_summary.csv")
    with open(path, newline="", encoding="utf-8") as f:
        return capsys.readouterr().out, list(csv.DictReader(f))


@pytest.mark.parametrize("name", ["custom_jsonl", "gsm8k"])
def test_the_summary_and_the_csv(run, tmp_path, capsys, name):
    result = {**run(wrong=range(4)), "eval_name": name}
    text, rows = _summary([result], tmp_path / "with", capsys)
    line = "  - 95% interval: 58.40-91.93% (16 of 20 scored questions)\n"
    assert text.count(line) == 1
    suite, *categories = rows
    assert list(suite)[-2:] == ["CI95 Low (%)", "CI95 High (%)"]
    assert (suite["Accuracy (%)"], suite["CI95 Low (%)"],
            suite["CI95 High (%)"]) == ("80.00", "58.40", "91.93")
    assert all(c["CI95 Low (%)"] == c["CI95 High (%)"] == "-"
               for c in categories)


def test_a_suite_without_an_interval_prints_none(run, tmp_path, capsys):
    result = {**run(wrong=range(4)), "eval_name": "mmlu"}
    text, rows = _summary([result], tmp_path / "without", capsys)
    assert "80.00" in text and "95% interval" not in text
    assert {r["CI95 Low (%)"] for r in rows} == {"-"}
