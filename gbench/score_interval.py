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

"""The 95% interval of one suite score, for the summary and eval_summary.csv.

16 right of 20 and 1,600 right of 2,000 are both 80%, but the first allows
58.4-91.9% and the second 78.2-81.7%. The interval is computed from a saved
result when the summary is written; no score and no eval_*.json changes.

A Wilson interval holds for a share of independent questions, each asked once
and right or wrong. A wrong interval is worse than none, so score_interval
returns None unless the suite is listed in INDEPENDENT_SUITES and the result's
own samples reproduce its headline.
"""

from __future__ import annotations

import math
from typing import Any, Dict, NamedTuple, Optional, Tuple

from .compare import _Z95
from .merge import _shard_label, _trace_identity

#: Suites whose headline is right / scored questions and whose questions stand
#: alone. A suite is left out until its headline and its items have been read:
#: not here are, for example, suites with several questions per passage, image
#: or video (boolq, chartqa, docvqa, hellaswag), twin or translated items
#: (winogrande, multilingual_mmlu, multijail), repeated questions (gpqa, aime,
#: lcb), graded or averaged headlines, and humanitys_last_exam and hle_diamond,
#: which record their upstream's own accuracy_ci95_half_width.
INDEPENDENT_SUITES = frozenset(
    {
        "arc_challenge",
        "arc_easy",
        "browsecomp",
        "custom_jsonl",
        "frames",
        "gsm8k",
        "gsm8k_base",
        "humaneval_base",
        "mbpp_base",
        "nq_open",
        "simpleqa",
        "simpleqa_verified",
    }
)


class ScoreInterval(NamedTuple):
    """A 95% interval in percent, and the counts it was computed from."""

    low: float
    high: float
    correct: int
    scored: int


def wilson_interval(correct: int, n: int) -> Optional[Tuple[float, float]]:
    """95% Wilson score interval of correct / n as fractions; None for n = 0.

    Unlike the Wald interval it keeps a width at 0 of n and n of n."""
    if n <= 0:
        return None
    z2 = _Z95**2
    centre = (correct + z2 / 2) / (n + z2)
    half = _Z95 * math.sqrt(correct * (n - correct) / n + z2 / 4) / (n + z2)
    # Exact at the ends, where rounding would leave 1e-17 or 0.9999999.
    low = 0.0 if correct == 0 else centre - half
    high = 1.0 if correct == n else centre + half
    return low, high


def score_interval(result: Dict[str, Any]) -> Optional[ScoreInterval]:
    """The interval of a suite's headline over its scored questions, or None
    when it is not a share of independent right-or-wrong questions."""
    from .runners.eval_suites.base import is_scored

    accuracy = result.get("accuracy")
    if (
        str(result.get("eval_name") or "").lower() not in INDEPENDENT_SUITES
        or result.get("failed")
        or result.get("smoke")
        or result.get("low_diversity")
        or result.get("higher_is_better") is False
        or _shard_label(result) is not None
        or not isinstance(accuracy, (int, float))
        or isinstance(accuracy, bool)
        or not math.isfinite(accuracy)
    ):
        return None
    traces = result.get("sample_traces")
    if not isinstance(traces, list) or not all(
        isinstance(t, dict) and t.get("sample_key") for t in traces
    ):
        return None
    # A question asked twice (--attempt-count, a repeated row) is one
    # observation, not two.
    if len({_trace_identity(t)[0] for t in traces}) != len(traces):
        return None
    scored = [t.get("is_correct") for t in traces if is_scored(t)]
    n = len(scored)
    if not n or not all(isinstance(s, bool) for s in scored):
        return None
    correct = sum(scored)
    if (
        result.get("correct_answers") != correct
        or result.get("effective_n", n) != n
        or abs(100.0 * correct / n - accuracy) > 0.011
    ):
        return None
    bounds = wilson_interval(correct, n)
    assert bounds is not None  # n > 0
    return ScoreInterval(100.0 * bounds[0], 100.0 * bounds[1], correct, n)
