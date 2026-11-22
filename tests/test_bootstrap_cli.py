"""Bootstrap intervals (bootstrap.py, report "intervals") and the command line (cli.py)."""
from __future__ import annotations

import json
from pathlib import Path

from conftest import GOLD, PERFECT

from thesis_scorer import bootstrap, cli, structured


def test_mean_interval_is_deterministic_and_holds_the_mean() -> None:
    xs = [0.0, 1.0, 1.0, 0.5, 0.0, 1.0, 0.25, 0.75]
    iv = bootstrap.mean_interval(xs)
    assert iv == bootstrap.mean_interval(xs)                     # fixed seed: same interval every time
    assert 0.0 <= iv[0] < sum(xs) / len(xs) < iv[1] <= 1.0
    assert bootstrap.mean_interval([0.4, 0.4, None]) == [0.4, 0.4]   # no spread, n/a left out
    assert bootstrap.mean_interval([None]) is None and bootstrap.mean_interval([]) is None
    assert bootstrap.mean_interval(xs * 10)[1] - bootstrap.mean_interval(xs * 10)[0] < iv[1] - iv[0]


def test_paired_interval_sees_a_steady_gain_and_a_noisy_one() -> None:
    a = [0.0, 0.5, 1.0, 0.0, 0.5, 1.0, 0.0, 0.5]
    steady = [x + 0.1 for x in a]                                   # every question up by 0.1
    assert bootstrap.paired_interval(a, steady) == [0.1, 0.1] and not bootstrap.contains_zero([0.1, 0.1])
    noisy = [1.0, 0.0, 1.0, 1.0, 0.0, 0.5, 0.0, 0.5]                # up on some, down on others
    assert bootstrap.contains_zero(bootstrap.paired_interval(a, noisy))


def test_run_intervals_cover_the_headline_totals() -> None:
    def q(l3: float, answerable: bool = True, hall: bool = False) -> dict:
        return {"answerable": answerable, "l0": 1.0 if answerable else None, "l1": 0.5 if answerable else None,
                "l2": {"recall": 0.5, "precision": 1.0, "name_ok": 1.0} if answerable else
                      {"recall": None, "precision": None, "name_ok": None},
                "l3": {"score": l3, "hallucination": hall}, "advisor": {"score": 1.0}}
    iv = structured.run_intervals([q(1.0), q(0.0), q(1.0), q(0.0, False, True), q(1.0, False)])
    assert iv["method"] == bootstrap.METHOD
    assert iv["l1"] == [0.5, 0.5] and iv["advisor"] == [1.0, 1.0]
    assert iv["l3"][0] < 2 / 3 < iv["l3"][1]                         # answerable questions only
    assert iv["not_reported_accuracy"][0] <= 0.5 <= iv["not_reported_accuracy"][1]
    assert set(iv) == {"method", "l0", "l1", "l2_recall", "l2_precision", "l2_name_ok", "l3", "advisor",
                       "not_reported_accuracy", "not_reported_hallucination", "l1_paper", "l2_complete",
                       "l2_complete_upper"}


def test_cli_scores_files_and_compares_reports(tmp_path: Path, capsys) -> None:
    out = tmp_path / "report.json"
    assert cli.main(["score", str(GOLD), str(PERFECT), "--questions", "Q-med-01,Q-med-02", "--out", str(out)]) == 0
    rep = json.loads(out.read_text())
    assert rep["totals"]["questions"] == 2 and rep["totals"]["l3"] == 1.0
    assert json.loads(capsys.readouterr().out)["l3"] == 1.0                     # stdout: the totals
    worse = json.loads(out.read_text())
    worse["questions"]["Q-med-02"]["l3"]["score"] = 0.0
    (tmp_path / "worse.json").write_text(json.dumps(worse))
    assert cli.main(["compare", str(out), str(tmp_path / "worse.json"), "--key", "l3"]) == 0
    got = json.loads(capsys.readouterr().out)
    assert got["questions"] == 2 and got["difference"] == -0.5 and got["may_be_noise"]
