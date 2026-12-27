import json
from pathlib import Path

import torch
import yaml

from surgisense.context import build_state
from surgisense.data import (
    CLASSES,
    SOURCE_TO_CONTIGUOUS,
    assert_disjoint_splits,
    coco_to_records,
    flip_boxes,
)
from surgisense.detector import ToolDetector, detection_loss, predict
from surgisense.metrics import detection_metrics


def test_disjoint_splits_reject_leakage():
    try:
        assert_disjoint_splits({"train": ["1"], "val": ["1"], "test": ["2"]})
    except ValueError:
        return
    raise AssertionError("shared video was accepted")


def test_coco_records_and_split_boxes():
    coco = {
        "images": [{"id": 3, "width": 640, "height": 512, "file_name": "0000000003.jpg"}],
        "annotations": [
            {"id": 1, "image_id": 3, "category_id": 11, "bbox": [10, 20, 30, 40]},
            {"id": 2, "image_id": 3, "category_id": 99, "bbox": [0, 0, 10, 10]},
        ],
        "categories": [],
    }
    records, skipped = coco_to_records(coco, "7", "test")
    assert len(records) == 1
    assert records[0]["frame"] == 3
    assert records[0]["boxes"][0][4] == SOURCE_TO_CONTIGUOUS[11]
    assert skipped
    boxes = torch.tensor([[10.0, 5.0, 30.0, 25.0]])
    flipped = flip_boxes(boxes, 100)
    assert torch.allclose(flipped[0], torch.tensor([70.0, 5.0, 90.0, 25.0]))


def test_detector_forward_loss_and_checkpoint(tmp_path: Path):
    model = ToolDetector(len(CLASSES), pretrained=False)
    images = torch.rand(2, 3, 128, 128)
    pred = model(images)
    assert pred.shape == (2, 1 + len(CLASSES) + 4, 8, 8)
    batch = [
        {"boxes": torch.tensor([[16.0, 16.0, 48.0, 48.0]]), "labels": torch.tensor([3])},
        {"boxes": torch.zeros(0, 4), "labels": torch.zeros(0, dtype=torch.long)},
    ]
    losses = detection_loss(pred, batch, stride=16)
    losses["loss"].backward()
    assert torch.isfinite(losses["loss"])
    path = tmp_path / "det.pt"
    torch.save({"model": model.state_dict(), "classes": CLASSES}, path)
    again = ToolDetector(len(CLASSES), pretrained=False)
    again.load_state_dict(torch.load(path, weights_only=True)["model"])
    again.eval()
    dets = predict(again(images), (128, 128))
    assert len(dets) == 2
    assert dets[0]["boxes"].ndim == 2 and dets[0]["scores"].ndim == 1


def test_map_perfect_and_miss():
    box = torch.tensor([[8.0, 8.0, 40.0, 30.0]])
    perfect = {
        "image_id": "v:0",
        "pred_boxes": box,
        "pred_scores": torch.tensor([0.9]),
        "pred_labels": torch.tensor([1]),
        "gt_boxes": box.clone(),
        "gt_labels": torch.tensor([1]),
    }
    hit = detection_metrics([perfect], 3)
    assert hit["map50"] > 0.99
    miss = dict(perfect)
    miss["pred_boxes"] = torch.tensor([[80.0, 80.0, 100.0, 100.0]])
    assert detection_metrics([miss], 3)["map50"] == 0.0


def test_config_roundtrip(tmp_path: Path):
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump({"splits": {"train": ["1"], "val": ["2"], "test": ["3"]}}))
    from surgisense.data import load_config

    cfg = load_config(path)
    assert_disjoint_splits(cfg["splits"])


def test_publish_order_swaps_pairs():
    import importlib.util

    spec = importlib.util.spec_from_file_location("perception_node", Path(__file__).parents[1] / "ros2/perception_node.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.publish_order(6, 0) == [0, 1, 2, 3, 4, 5]
    assert mod.publish_order(6, 2) == [0, 1, 3, 2, 5, 4]


def test_state_records_events_and_survives_json():
    tools = [{"name": "needle driver", "score": 0.8, "box": [0, 0, 1, 1]}]
    state = build_state(1.0, "7", 2, tools, {"needle driver": 0.7}, 0.5, history=[["clip applier"]], prev_uncertain=True)
    assert state.confidence == 0.7 and not state.uncertain
    assert state.events == ["entered:needle driver", "exited:clip applier", "became_confident"]
    assert json.loads(json.dumps(state.to_dict()))["tools"] == tools
