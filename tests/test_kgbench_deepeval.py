"""Opt-in practice checks for a Haiku DeepEval judge through the Claude Code gateway."""
import os

import pytest

pytestmark = pytest.mark.skipif(os.environ.get("RUN_KGBENCH_DEEPEVAL") != "1", reason="live Haiku practice test")


@pytest.mark.parametrize(("answer", "expected"), [
    ("The median was about four percent across pairs from one court system.", True),
    ("The median was about forty percent across pairs from one court system.", False),
    ("Every opinion had four percent coverage across all court systems.", False),
])
def test_practice_answer(answer, expected):
    pytest.importorskip("deepeval")
    from deepeval.metrics import GEval
    from deepeval.test_case import LLMTestCase, SingleTurnParams
    from thesis_scorer.deepeval_haiku import HaikuJudge

    metric = GEval(name="Required answer", evaluation_steps=[
        "Check whether the answer states that the median relevant span was about four percent.",
        "Check whether it says the data came from one court system.",
        "Check whether it avoids claiming that every opinion had four percent coverage."
    ], evaluation_params=[SingleTurnParams.ACTUAL_OUTPUT], model=HaikuJudge(), threshold=0.5, async_mode=False)
    case = LLMTestCase(input="What share of tokens was relevant?", actual_output=answer)
    metric.measure(case)
    assert (metric.score >= 0.5) == expected, metric.reason
