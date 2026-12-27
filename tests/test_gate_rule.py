"""The threshold rule, and the README numbers that follow from committed result files. No torch needed."""

import json
from pathlib import Path

import pytest

from surgisense import gate_report

ROOT = Path(__file__).resolve().parent.parent


def row(confidence, right=True, tool="needle driver"):
    return {"video": "4", "frame": 0, "tool": tool, "confidence": confidence, "present": right, "localized": right}


def test_operating_point_counts_only_tracked_frames():
    p = gate_report.operating_point([row(0.9), row(0.8, right=False), row(0.2, right=False), row(0.0, False, tool=None)], 0.5, "present")
    assert (p["tracked"], p["wrong"], p["coverage"], p["wrong_rate"]) == (2, 1, 0.5, 0.5)
    empty = gate_report.operating_point([row(0.1)], 0.5, "present")
    assert (empty["tracked"], empty["wrong_rate"], empty["wrong_rate_95"]) == (0, None, None)


def test_threshold_is_the_lowest_one_with_a_safe_upper_bound():
    rows = [row(0.9) for _ in range(1200)] + [row(0.4, right=False) for _ in range(300)]
    chosen = gate_report.choose_threshold(rows, 0.1, 30)
    assert chosen["found"] and chosen["threshold"] == 0.45


def test_clustered_errors_count_as_more_uncertain_than_scattered_ones():
    clustered = [row(0.9, right=i >= 27) for i in range(300)]
    scattered = [row(0.9, right=i % 11 != 0) for i in range(300)]
    a, b = (gate_report.operating_point(r, 0.5, "present") for r in (clustered, scattered))
    assert abs(a["wrong_rate"] - b["wrong_rate"]) < 0.01
    assert a["wrong_rate_95"][0] == 0.0 < 0.05 < b["wrong_rate_95"][0]


@pytest.mark.parametrize("wrong", [1, 30])
def test_an_error_never_makes_the_evidence_look_better(wrong):
    clean, dirty = ([row(0.9, right=i >= n) for i in range(30 * 36)] for n in (0, wrong))
    a, b = (gate_report.operating_point(r, 0.5, "localized")["wrong_rate_95"][1] for r in (clean, dirty))
    assert b > a
    assert gate_report.choose_threshold(dirty, 0.1, 30)["found"] is (wrong == 1)


def test_a_few_correct_frames_from_one_block_are_not_enough_evidence():
    rows = [row(0.9) for _ in range(30)] + [row(0.0, tool=None) for _ in range(480)]
    chosen = gate_report.choose_threshold(rows, 0.1, 30)
    assert not chosen["found"]
    assert chosen["sweep"][0]["wrong_rate_95"] == [0.0, pytest.approx(0.975)]


def test_one_block_with_a_single_error_is_not_enough_evidence():
    rows = [row(0.9, right=i > 0) for i in range(30)] + [row(0.0, tool=None) for _ in range(480)]
    assert not gate_report.choose_threshold(rows, 0.1, 30)["found"]


@pytest.mark.parametrize("blocks,found", [(35, False), (36, True)])
def test_the_rule_needs_36_independent_blocks_at_a_limit_of_one_in_ten(blocks, found):
    assert gate_report.choose_threshold([row(0.9)] * (30 * blocks), 0.1, 30)["found"] is found


def test_the_readme_states_the_temporal_false_alarms_from_the_results_file():
    readme = (ROOT / "README.md").read_text()
    presence = json.loads((ROOT / "evaluation/results.json").read_text())["presence"]
    gru, frame = (presence[k]["test"]["absent_class_false_alarms"] for k in ("best", "frame"))
    for tool in ("cadiere forceps", "needle driver"):
        assert f"{tool} on {gru[tool]}" in readme and f"(linear head: {frame[tool]})" in readme


def test_the_readme_states_why_validation_cannot_show_the_error():
    readme = (ROOT / "README.md").read_text()
    rows = json.loads((ROOT / "evaluation/gate_rows.json").read_text())
    val, test = ([r for r in rows[s] if r["tool"] == "needle driver"] for s in ("val", "test"))
    share = sum(r["present"] for r in rows["val"]) / len(rows["val"])
    assert f"{share:.0%} of all validation frames" in readme
    assert f"{sum(r['present'] for r in val)} of {len(val)}" in readme
    assert f"{sum(r['present'] for r in test)} of {len(test)}" in readme
