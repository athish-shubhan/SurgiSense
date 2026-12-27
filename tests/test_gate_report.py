"""The hold threshold, the published gate numbers and the error tables."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from test_gate_rule import row

from surgisense import download, evaluate, gate_report
from surgisense.context import build_state, tools_from
from surgisense.data import CLASSES

ROOT = Path(__file__).resolve().parent.parent


def test_without_a_safe_threshold_the_gate_holds_everything():
    chosen = gate_report.choose_threshold([row(1.0, right=False)] * 100, 0.1, 30)
    assert not chosen["found"]
    state = build_state(0.0, "7", 0, [{"name": "needle driver", "score": 1.0, "box": []}], {"needle driver": 1.0}, chosen["threshold"])
    assert state.uncertain


def sample(boxes, scores, labels, gt_boxes, gt_labels, **extra):
    return {"video": "7", "frame": 0, "image_id": "7:0", "pred_boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "pred_scores": torch.tensor(scores), "pred_labels": torch.tensor(labels, dtype=torch.long),
            "gt_boxes": torch.tensor(gt_boxes, dtype=torch.float32).reshape(-1, 4), "gt_labels": torch.tensor(gt_labels, dtype=torch.long), **extra}


def test_calibration_and_runtime_choose_the_same_tool_with_the_same_confidence():
    rng = np.random.default_rng(3)
    for _ in range(300):
        n = int(rng.integers(0, 6))
        s = sample(rng.uniform(0, 200, (n, 4)).tolist(), rng.uniform(0, 1, n).tolist(), rng.integers(0, len(CLASSES), n).tolist(), [], [])
        prob = torch.tensor(rng.uniform(0, 1, len(CLASSES)), dtype=torch.float32)
        calibration = evaluate.gate_rows([s], [prob])[0]
        tools = tools_from(s["pred_boxes"], s["pred_scores"], s["pred_labels"], CLASSES)
        runtime = build_state(0.0, "7", 0, tools, {c: float(p) for c, p in zip(CLASSES, prob)}, 0.5)
        assert (runtime.target, runtime.confidence) == (calibration["tool"], calibration["confidence"])


def test_gate_rows_tell_a_wrong_tool_from_a_misplaced_one():
    box, far = [10.0, 10.0, 50.0, 50.0], [100.0, 100.0, 150.0, 150.0]
    prob = torch.ones(len(CLASSES))
    results = [evaluate.gate_rows([sample([p], [0.9], [label], [box], [2])], [prob])[0] for p, label in ((box, 2), (far, 2), (box, 3))]
    assert [(r["present"], r["localized"]) for r in results] == [(True, True), (True, False), (False, False)]


def test_failure_table_counts_every_box_once(tmp_path, monkeypatch):
    import cv2

    monkeypatch.setattr(evaluate, "OUT", tmp_path)
    file = str(tmp_path / "f.png")
    cv2.imwrite(file, np.zeros((200, 200, 3), np.uint8))
    a, b, c = [10, 10, 60, 60], [80, 80, 140, 140], [0, 150, 20, 190]
    s = sample([a, b], [0.9, 0.8], [2, 3], [a, b, c], [2, 2, 5], file=file)
    result = evaluate.failure_analysis([s], (200, 200))
    assert result["boxes"] == 3
    assert result["by_tool"][CLASSES[2]] == {"right_tool": 1, "wrong_tool": 1, "missed": 0}
    assert result["by_tool"][CLASSES[5]] == {"right_tool": 0, "wrong_tool": 0, "missed": 1}
    assert result["wrong_names"] == {f"{CLASSES[2]} -> {CLASSES[3]}": 1}
    assert result["missed_by_condition"]["touches_border"] == {"missed": 1, "boxes": 1, "rate": 1.0}
    assert result["missed_by_condition"]["not_at_border"]["missed"] == 0


def assert_close(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        [assert_close(a[k], b[k]) for k in a]
    elif isinstance(a, list):
        assert len(a) == len(b)
        [assert_close(x, y) for x, y in zip(a, b)]
    else:
        assert a == (pytest.approx(b) if isinstance(b, float) else b)


def test_published_gate_numbers_follow_from_the_committed_rows(tmp_path):
    rows = json.loads((ROOT / "evaluation/gate_rows.json").read_text())
    assert {s: len(r) for s, r in rows.items()} == {"val": 512, "test": 871}
    gate_report.write(rows, yaml.safe_load((ROOT / "configs/default.yaml").read_text()), tmp_path)
    for name in ("threshold.json", "gate_report.json"):
        assert_close(json.loads((tmp_path / name).read_text()), json.loads((ROOT / "evaluation" / name).read_text()))


def boxes(*rows):
    return torch.tensor(rows, dtype=torch.float32)


def one_tool(pred, scores, gt, tool="needle driver"):
    label = CLASSES.index(tool)
    return {"video": "7", "frame": 0, "pred_boxes": boxes(*pred), "pred_scores": torch.tensor(scores), "pred_labels": torch.full((len(pred),), label),
            "gt_boxes": boxes(*gt), "gt_labels": torch.full((len(gt),), label)}


def test_a_box_in_the_wrong_place_is_present_but_not_localized():
    everything = [1.0] * len(CLASSES)
    good = one_tool([[0, 0, 100, 100]], [0.9], [[0, 0, 100, 60]])  # IoU 0.6
    bad = one_tool([[0, 0, 100, 100]], [0.9], [[0, 0, 100, 40]])  # IoU 0.4
    rows = evaluate.gate_rows([good, bad], [everything, everything])
    assert [(r["present"], r["localized"]) for r in rows] == [(True, True), (True, False)]


def test_two_detections_cannot_share_one_box():
    twice = one_tool([[0, 0, 100, 100], [0, 0, 100, 90]], [0.9, 0.8], [[0, 0, 100, 100], [0, 0, 100, 80]])
    assert set(evaluate._match(twice)) == {0, 1}


def test_a_download_that_is_not_the_expected_file_is_not_kept(tmp_path):
    source, dest = tmp_path / "source.zip", tmp_path / "raw/clips.zip"
    source.write_bytes(b"clips")
    with pytest.raises(SystemExit, match="not the file"):
        download.fetch(source.as_uri(), dest, "0" * 64)
    assert not list((tmp_path / "raw").iterdir())
    download.fetch(source.as_uri(), dest, hashlib.sha256(b"clips").hexdigest())
    assert dest.read_bytes() == b"clips"
