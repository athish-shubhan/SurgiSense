"""Evaluate detectors, temporal models, ablations, and failure modes."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from surgisense import gate_report
from surgisense.context import gate, tools_from
from surgisense.data import CLASSES, FrameDataset, collate, load_config, load_index, records_for_split
from surgisense.detector import ToolDetector, predict
from surgisense.experiment import device, hardware
from surgisense.metrics import detection_metrics, flicker, multilabel_report, segment_iou
from surgisense.temporal import FramePresence, TemporalPresence, left_padded_window

OUT = Path("evaluation")


def _clean(obj):
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean(v) for v in obj]
    if isinstance(obj, float):
        return None if obj != obj else obj
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return None if v != v else v
    if isinstance(obj, (np.integer,)):
        return int(obj)
    return obj


def load_detector(path: Path, dev) -> tuple[torch.nn.Module, dict]:
    if not path.exists():
        raise SystemExit(f"missing checkpoint {path}. Train it before evaluation.")
    ckpt = torch.load(path, map_location=dev, weights_only=True)
    model = ToolDetector(len(CLASSES), pretrained=False)
    model.load_state_dict(ckpt["model"])
    model.to(dev).eval()
    return model, ckpt


def collect(model, records, dev, cfg) -> list[dict]:
    size = (cfg["image_height"], cfg["image_width"])
    loader = DataLoader(
        FrameDataset(records, augment=False, image_size=size),
        batch_size=cfg["batch_size"],
        shuffle=False,
        collate_fn=collate,
    )
    samples = []
    for images, batch in loader:
        dets = predict(
            model(images.to(dev)),
            (cfg["image_height"], cfg["image_width"]),
            stride=cfg["stride"],
            score_thresh=cfg["score_thresh"],
            nms_iou=cfg["nms_iou"],
            max_det=cfg["max_det"],
        )
        for det, sample in zip(dets, batch):
            samples.append(
                {
                    "image_id": f"{sample['video']}:{sample['frame']}",
                    "video": sample["video"],
                    "frame": sample["frame"],
                    "file": sample["file"],
                    "pred_boxes": det["boxes"],
                    "pred_scores": det["scores"],
                    "pred_labels": det["labels"],
                    "gt_boxes": sample["boxes"],
                    "gt_labels": sample["labels"],
                }
            )
    return samples


def load_temporal(path: Path, dev):
    ckpt = torch.load(path, map_location=dev, weights_only=True)
    if ckpt["kind"] == "frame":
        model = FramePresence(ckpt["dim"], len(CLASSES))
    else:
        model = TemporalPresence(ckpt["dim"], ckpt["hidden"], len(CLASSES))
    model.load_state_dict(ckpt["model"])
    model.to(dev).eval()
    return model, ckpt


@torch.no_grad()
def presence_probs(model, ckpt, records, feats, dev) -> torch.Tensor:
    probs = torch.zeros(len(records), len(CLASSES))
    if ckpt["kind"] == "frame":
        for i in range(0, len(feats), 64):
            probs[i : i + 64] = torch.sigmoid(model(feats[i : i + 64].to(dev))).cpu()
        return probs
    window = int(ckpt["window"])
    by_video: dict[str, list[int]] = {}
    for i, rec in enumerate(records):
        by_video.setdefault(rec["video"], []).append(i)
    for idxs in by_video.values():
        idxs = sorted(idxs, key=lambda i: records[i]["frame"])
        for t, i in enumerate(idxs):
            seq = left_padded_window(feats[idxs[max(0, t - window + 1) : t + 1]], window)
            probs[i] = torch.sigmoid(model(seq[None].to(dev)))[0].cpu()
    return probs


def rescale(samples, probs) -> list[dict]:
    gated = []
    for sample, prob in zip(samples, probs):
        if len(sample["pred_scores"]):
            scores = sample["pred_scores"] * prob[sample["pred_labels"]]
        else:
            scores = sample["pred_scores"]
        gated.append({**sample, "pred_scores": scores})
    return gated


def hard_gate(samples, probs, thr=0.5) -> list[dict]:
    gated = []
    for sample, prob in zip(samples, probs):
        if len(sample["pred_scores"]) == 0:
            gated.append(sample)
            continue
        keep = prob[sample["pred_labels"]] >= thr
        gated.append(
            {
                **sample,
                "pred_boxes": sample["pred_boxes"][keep],
                "pred_scores": sample["pred_scores"][keep],
                "pred_labels": sample["pred_labels"][keep],
            }
        )
    return gated


def gt_presence(records) -> torch.Tensor:
    y = torch.zeros(len(records), len(CLASSES))
    for i, rec in enumerate(records):
        for box in rec["boxes"]:
            y[i, int(box[4])] = 1
    return y


def temporal_summary(records, probs, target) -> dict:
    pred_b = probs >= 0.5
    tgt_b = target >= 0.5
    report = multilabel_report(probs, target, CLASSES)
    by_video: dict[str, list[int]] = {}
    for i, rec in enumerate(records):
        by_video.setdefault(rec["video"], []).append(i)
    seg, pred_flick, gt_flick = [], [], []
    for idxs in by_video.values():
        idxs = sorted(idxs, key=lambda i: records[i]["frame"])
        seg.append(segment_iou(pred_b[idxs], tgt_b[idxs]))
        pred_flick.append(flicker(pred_b[idxs]))
        gt_flick.append(flicker(tgt_b[idxs]))
    report["segment_iou"] = float(np.mean(seg)) if seg else None
    report["pred_flicker"] = float(np.mean(pred_flick)) if pred_flick else None
    report["gt_flicker"] = float(np.mean(gt_flick)) if gt_flick else None
    return report


def _iou(a, b) -> float:
    tl = torch.max(a[:2], b[:2])
    br = torch.min(a[2:], b[2:])
    wh = (br - tl).clamp(min=0)
    inter = float(wh[0] * wh[1])
    area_a = float((a[2] - a[0]).clamp(min=0) * (a[3] - a[1]).clamp(min=0))
    area_b = float((b[2] - b[0]).clamp(min=0) * (b[3] - b[1]).clamp(min=0))
    return inter / (area_a + area_b - inter + 1e-7)


def gate_rows(samples, probs) -> list[dict]:
    """What the gate chooses on each frame, and whether the ground truth agrees.

    `present`: that tool is somewhere in the frame. `localized`: one of its boxes is also found at
    IoU 0.5 by the detection that set the confidence.
    """
    rows = []
    for sample, prob in zip(samples, probs):
        tools = tools_from(sample["pred_boxes"], sample["pred_scores"], sample["pred_labels"], CLASSES)
        tool, confidence = gate(tools, {name: float(p) for name, p in zip(CLASSES, prob)})
        truth = [box for box, label in zip(sample["gt_boxes"], sample["gt_labels"]) if CLASSES[int(label)] == tool]
        best = max((t for t in tools if t["name"] == tool), key=lambda t: t["score"], default=None)
        rows.append(
            {
                "video": sample["video"],
                "frame": sample["frame"],
                "tool": tool,
                "confidence": confidence,
                "present": bool(truth),
                "localized": best is not None and any(_iou(torch.tensor(best["box"]), box) >= 0.5 for box in truth),
            }
        )
    return rows


def _match(sample, score_thr=0.05, iou_thr=0.5) -> dict[int, str]:
    """Ground-truth box index -> name of the detection matched to it, best scores first, whatever its class."""
    matched: dict[int, str] = {}
    for i in sample["pred_scores"].argsort(descending=True).tolist():
        if float(sample["pred_scores"][i]) < score_thr:
            continue
        free = [(_iou(sample["pred_boxes"][i], gt), j) for j, gt in enumerate(sample["gt_boxes"]) if j not in matched]
        best_iou, best_j = max(free, default=(0.0, -1))
        if best_iou >= iou_thr:
            matched[best_j] = CLASSES[int(sample["pred_labels"][i])]
    return matched


def confusion(samples) -> np.ndarray:
    mat = np.zeros((len(CLASSES), len(CLASSES)), dtype=np.int64)
    for sample in samples:
        for j, name in _match(sample).items():
            mat[int(sample["gt_labels"][j]), CLASSES.index(name)] += 1
    return mat


def _scale_boxes(boxes, sx: float, sy: float):
    if not torch.is_tensor(boxes) or boxes.numel() == 0:
        return boxes
    out = boxes.clone()
    out[:, [0, 2]] *= sx
    out[:, [1, 3]] *= sy
    return out


def failure_analysis(samples, model_hw: tuple[int, int]) -> dict:
    """What happened to every ground-truth box at IoU 0.5 and score 0.05.

    Each box is counted once: right tool, wrong tool (a box in the right place with another name) or missed.
    The conditions overlap, so each has its own denominator and they do not add up to a total.
    """
    outcome = {name: {"right_tool": 0, "wrong_tool": 0, "missed": 0} for name in CLASSES}
    named_as: dict[str, int] = {}
    conditions = {k: [0, 0] for k in ("touches_border", "not_at_border", "under_32_px", "at_least_32_px", "motion_over_15", "motion_up_to_15")}
    examples = []
    prev = {}
    for sample in samples:
        img = cv2.imread(sample["file"])
        if img is None:
            raise SystemExit(f"cannot read {sample['file']}")
        height, width = img.shape[:2]
        sx, sy = width / model_hw[1], height / model_hw[0]
        sample = {
            **sample,
            "gt_boxes": _scale_boxes(sample["gt_boxes"], sx, sy),
            "pred_boxes": _scale_boxes(sample["pred_boxes"], sx, sy),
        }
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        motion = None
        last = prev.get(sample["video"])
        if last is not None and last[0] + 1 == sample["frame"]:
            motion = float(np.mean(np.abs(gray - last[1])))
        prev[sample["video"]] = (sample["frame"], gray)
        matched = _match(sample)
        for j, (box, label) in enumerate(zip(sample["gt_boxes"], sample["gt_labels"])):
            name = CLASSES[int(label)]
            x1, y1, x2, y2 = [float(v) for v in box]
            border = x1 <= 2 or y1 <= 2 or x2 >= width - 2 or y2 >= height - 2
            small = x2 - x1 < 32 or y2 - y1 < 32
            missed = j not in matched
            flags = ["touches_border" if border else "not_at_border", "under_32_px" if small else "at_least_32_px"]
            if motion is not None:
                flags.append("motion_over_15" if motion > 15 else "motion_up_to_15")
            for flag in flags:
                conditions[flag][0] += int(missed)
                conditions[flag][1] += 1
            if missed:
                outcome[name]["missed"] += 1
                kinds = [k for k, on in (("border", border), ("small", small), ("motion", motion is not None and motion > 15)) if on]
                examples += [(sample, kind) for kind in kinds or ["missed"]]
            elif matched[j] == name:
                outcome[name]["right_tool"] += 1
            else:
                outcome[name]["wrong_tool"] += 1
                pair = f"{name} -> {matched[j]}"
                named_as[pair] = named_as.get(pair, 0) + 1
                examples.append((sample, "wrong_tool"))
    return {
        "boxes": sum(sum(row.values()) for row in outcome.values()),
        "by_tool": {name: row for name, row in outcome.items() if sum(row.values())},
        "wrong_names": dict(sorted(named_as.items(), key=lambda kv: -kv[1])),
        "missed_by_condition": {k: {"missed": m, "boxes": n, "rate": m / n if n else None} for k, (m, n) in conditions.items()},
        "example_images": _save_examples(examples),
    }


def _save_examples(examples) -> list[str]:
    dest = OUT / "failure_cases"
    dest.mkdir(parents=True, exist_ok=True)
    saved, seen = [], set()
    for sample, kind in examples:
        if kind in seen:
            continue
        img = cv2.imread(sample["file"])
        if img is None:
            continue
        for box, lab in zip(sample["gt_boxes"], sample["gt_labels"]):
            x1, y1, x2, y2 = [int(v) for v in box]
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 180, 0), 2)
            cv2.putText(img, CLASSES[int(lab)], (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 180, 0), 1)
        for box, lab, score in zip(sample["pred_boxes"], sample["pred_labels"], sample["pred_scores"]):
            if not float(score) >= 0.2:
                continue
            x1, y1, x2, y2 = [int(v) for v in box]
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 220), 2)
            cv2.putText(img, f"{CLASSES[int(lab)]} {float(score):.2f}", (x1, min(img.shape[0] - 4, y2 + 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 220), 1)
        path = dest / f"{kind}_{sample['video']}_{sample['frame']}.jpg"
        cv2.imwrite(str(path), img)
        saved.append(str(path))
        seen.add(kind)
        if len(seen) >= 6:
            break
    return saved


def plot_confusion(mat: np.ndarray, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(mat, cmap="Blues")
    ax.set_xticks(range(len(CLASSES)), [c.replace(" ", "\n") for c in CLASSES], fontsize=7)
    ax.set_yticks(range(len(CLASSES)), CLASSES, fontsize=7)
    ax.set_xlabel("predicted")
    ax.set_ylabel("ground truth")
    ax.set_title("Matched detections at IoU 0.5")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def fmt(v) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, float):
        return f"{v:.3f}"
    return str(v)


def write_report(results: dict, path: Path) -> None:
    d = results["detectors"]
    lines = [
        "# SurgiSense evaluation",
        "",
        "Test clip is video 7. Validation clip is video 4. Metrics below are computed from the trained checkpoints.",
        "",
        "## Detection",
        "",
        "| model | val mAP@0.5 | test mAP@0.5 | test mAP@0.5:0.95 | test F1 @ score 0.5 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for name, row in d.items():
        lines.append(
            f"| {name} | {fmt(row['val_map50'])} | {fmt(row['test']['map50'])} | {fmt(row['test']['map50_95'])} | {fmt(row['test']['f1_at_0.5'])} |"
        )
    lines += [
        "",
        "Validation AP@0.5 by class. Selection uses the mean of these, so a class at 0 for both models leaves one class deciding:",
        "",
    ]
    for name, row in d.items():
        per_class = ", ".join(f"{CLASSES[int(c)]} {fmt(ap)}" for c, ap in row["val"]["per_class_ap50"].items())
        lines.append(f"- {name}: {per_class}")
    lines += [
        "",
        "## Temporal presence",
        "",
        "| model | val macro-F1 | test macro-F1 | test segment IoU | pred flicker | gt flicker |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for name, row in results["presence"].items():
        lines.append(
            f"| {name} | {fmt(row.get('val_macro_f1'))} | {fmt(row['test']['macro_f1'])} | {fmt(row['test'].get('segment_iou'))} | {fmt(row['test'].get('pred_flicker'))} | {fmt(row['test'].get('gt_flicker'))} |"
        )
    g = results["gating"]
    lines += [
        "",
        "## Temporal gating of the selected detector",
        "",
        f"Selected detector: `{results['selected_detector']}`.",
        "",
        f"- ungated test mAP@0.5: {fmt(g['ungated_map50'])}",
        f"- score × temporal probability, test mAP@0.5: {fmt(g['soft_map50'])}",
        f"- drop boxes whose temporal probability is below 0.5, test mAP@0.5: {fmt(g['hard_map50'])}",
        "",
        "Macro-F1 averages over the tools that occur in the clip. Frames where a model reported a tool that never occurs:",
        "",
    ]
    for name, row in results["presence"].items():
        alarms = ", ".join(f"{tool} {n}" for tool, n in row["test"]["absent_class_false_alarms"].items()) or "none"
        lines.append(f"- {name}: {alarms}")
    gate_result = results["gate"]
    chosen = gate_result["chosen"]
    lines += [
        "",
        "## Hold gate",
        "",
        f"Threshold from validation: {fmt(chosen['threshold'])}" + ("." if chosen["found"] else ", which holds on every frame: no threshold met the rule."),
        f"Rule: {chosen['rule']}. For this choice, wrong means the named tool was not found at IoU 0.5.",
        "",
        "| clip | frames | arm acts on | tool not in the frame | 95% interval |",
        "| --- | --- | --- | --- | --- |",
    ]
    for split, row in gate_result["splits"].items():
        used = row["tool_not_in_frame"]
        interval = "n/a" if used["wrong_rate_95"] is None else " to ".join(fmt(v) for v in used["wrong_rate_95"])
        lines.append(f"| {split} | {row['frames']} | {used['tracked']} ({fmt(used['coverage'])}) | {used['wrong']} ({fmt(used['wrong_rate'])}) | {interval} |")
    demo = gate_result["splits"]["test"]["demo"]
    low, high = demo["wrong_rate_95"] or (None, None)
    lines += [
        "",
        f"The recorded demo uses {demo['threshold']} instead, to show the arm moving. On the test clip that setting acts on "
        f"{demo['tracked']} frames and names a tool that is not there on {demo['wrong']} of them ({fmt(demo['wrong_rate'])}, 95% interval {fmt(low)} to {fmt(high)}).",
        "",
        "![Risk and coverage](gate_report.png)",
    ]
    failures = results["failures"]
    lines += [
        "",
        "## Error analysis",
        "",
        f"All {failures['boxes']} ground-truth boxes of the test clip, each counted once (IoU 0.5, score at least 0.05).",
        "",
        "| tool | right tool | found, wrong name | missed |",
        "| --- | --- | --- | --- |",
    ]
    lines += [f"| {name} | {r['right_tool']} | {r['wrong_tool']} | {r['missed']} |" for name, r in failures["by_tool"].items()]
    lines += ["", "| condition | missed | boxes | miss rate |", "| --- | --- | --- | --- |"]
    lines += [f"| {k.replace('_', ' ')} | {r['missed']} | {r['boxes']} | {fmt(r['rate'])} |" for k, r in failures["missed_by_condition"].items()]
    lines += [
        "",
        "Green boxes in `evaluation/failure_cases/` are ground truth. Red boxes are predictions with score at least 0.2.",
        "",
        "This is a research and simulation prototype. It is not clinically validated and it does not perform surgery.",
        "",
    ]
    path.write_text("\n".join(lines))


@torch.no_grad()
def score_detectors(splits: dict, cfg: dict, dev, ckpt_dir: Path = Path("checkpoints")) -> tuple[dict, dict]:
    """Run each saved detector on val and test. Returns (metrics per tag, raw samples per tag and split)."""
    detectors = {}
    collected = {}
    for tag in ("baseline", "aug"):
        model, ckpt = load_detector(ckpt_dir / f"detector_{tag}_best.pt", dev)
        collected[tag] = {split: collect(model, splits[split], dev, cfg) for split in ("val", "test")}
        detectors[tag] = {
            "val_map50": ckpt.get("best_map50"),
            "augment": ckpt.get("augment"),
            "test": detection_metrics(collected[tag]["test"], len(CLASSES)),
            "val": detection_metrics(collected[tag]["val"], len(CLASSES)),
        }
        print(
            f"{tag} val mAP@0.5 {detectors[tag]['val']['map50']:.3f}, test mAP@0.5 {detectors[tag]['test']['map50']:.3f}",
            file=sys.stderr,
        )
    return detectors, collected


def load_or_extract_features(path: Path, splits: dict, dev, cfg: dict, extract_fn=None) -> dict:
    """Frozen-encoder features for val/test, cached at `path`.

    `train_temporal` writes this file, but it also retrains and overwrites the temporal
    checkpoints. Extracting here lets the committed checkpoints be evaluated as they are.
    """
    if path.exists():
        feats = torch.load(path, weights_only=True)
        for split in ("val", "test"):
            if len(feats[split]) != len(splits[split]):
                raise SystemExit(f"{path} has {len(feats[split])} {split} rows for {len(splits[split])} frames. Delete it.")
        return feats
    if extract_fn is None:
        from surgisense.train_temporal import extract as extract_fn
    size = (cfg["image_height"], cfg["image_width"])
    print(f"{path} not found; extracting frozen features for val and test (no training)", file=sys.stderr)
    feats = {split: extract_fn(splits[split], dev, cfg["temporal"]["batch_size"], size) for split in ("val", "test")}
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(feats, path)
    return feats


def main() -> None:
    import argparse

    p = argparse.ArgumentParser(description="Evaluate SurgiSense checkpoints")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--index", default="data/processed/index.json")
    p.add_argument(
        "--detectors-only",
        action="store_true",
        help="only score the detector checkpoints and print the metrics as JSON on stdout (progress goes to stderr); writes nothing and needs no ImageNet weights",
    )
    args = p.parse_args()
    cfg = load_config(args.config)
    dev = device()
    index = load_index(args.index)
    splits = {name: records_for_split(index, name) for name in ("val", "test")}

    if args.detectors_only:
        detectors, _ = score_detectors(splits, cfg, dev)
        summary = {
            tag: {split: {k: d[split][k] for k in ("map50", "map50_95")} for split in ("val", "test")}
            for tag, d in detectors.items()
        }
        print(json.dumps(_clean({"device": str(dev), "detectors": summary}), indent=2))
        return

    feats = load_or_extract_features(Path("data/processed/features.pt"), splits, dev, cfg)
    OUT.mkdir(exist_ok=True)
    (OUT / "predictions").mkdir(exist_ok=True)

    detectors, collected = score_detectors(splits, cfg, dev)

    selected = max(detectors, key=lambda tag: detectors[tag]["val_map50"] or -1)
    presence = {}
    probs = {}
    for name, path in (("frame", "checkpoints/temporal_frame.pt"), ("best", "checkpoints/temporal_best.pt")):
        model, ckpt = load_temporal(Path(path), dev)
        for split in ("val", "test"):
            probs[(name, split)] = presence_probs(model, ckpt, splits[split], feats[split], dev)
        test_report = temporal_summary(splits["test"], probs[(name, "test")], gt_presence(splits["test"]))
        val_report = multilabel_report(probs[(name, "val")], gt_presence(splits["val"]), CLASSES)
        presence[name] = {"val_macro_f1": val_report["macro_f1"], "test": test_report, "kind": ckpt["kind"], "window": ckpt.get("window")}
        print(f"presence {name} test macro-F1 {test_report['macro_f1']:.3f}")

    base_samples = collected[selected]["test"]
    soft = rescale(base_samples, probs[("best", "test")])
    hard = hard_gate(base_samples, probs[("best", "test")])
    gating = {
        "ungated_map50": detection_metrics(base_samples, len(CLASSES))["map50"],
        "soft_map50": detection_metrics(soft, len(CLASSES))["map50"],
        "hard_map50": detection_metrics(hard, len(CLASSES))["map50"],
    }
    rows = {split: gate_rows(collected[selected][split], probs[("best", split)]) for split in ("val", "test")}
    (OUT / "gate_rows.json").write_text("{\n" + ",\n".join(
        f'"{split}": [\n' + ",\n".join(json.dumps(r) for r in split_rows) + "\n]" for split, split_rows in rows.items()) + "\n}\n")
    gate_result = gate_report.write(rows, cfg, OUT)
    mat = confusion(base_samples)
    plot_confusion(mat, OUT / "confusion_matrix.png")
    failures = failure_analysis(base_samples, (cfg["image_height"], cfg["image_width"]))
    results = {
        "hardware": hardware(),
        "selected_detector": selected,
        "detectors": detectors,
        "presence": presence,
        "gating": gating,
        "gate": gate_result,
        "failures": failures,
        "confusion_matrix": mat.tolist(),
    }
    (OUT / "results.json").write_text(json.dumps(_clean(results), indent=2))
    write_report(_clean(results), OUT / "report.md")
    print(f"wrote {OUT / 'results.json'}")


if __name__ == "__main__":
    main()
