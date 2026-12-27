"""How often the hold gate lets the arm act, and how often it then acts on the wrong tool.

`evaluate` saves one row per frame to `evaluation/gate_rows.json`: what the gate chose and whether
that was right. This module picks the threshold from the validation rows and reports both clips.
It needs only those rows, so the published numbers can be recomputed without the dataset:

    python -m surgisense gate-report
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

THRESHOLDS = [round(0.05 * i, 2) for i in range(1, 20)]
HOLD_ALWAYS = 1.01  # above any possible confidence
BLOCK = 30  # neighbouring frames are near copies, so the bootstrap resamples 30 s blocks, not frames
RESAMPLES = 2000


def zero_error_bound(blocks: int) -> float:
    """One-sided 97.5% upper bound on an error rate after `blocks` independent trials without an error."""
    return 1 - 0.025 ** (1 / blocks)


def upper_bound(blocks: int, wrong_rate: float) -> float:
    """The same bound when errors were seen: exact binomial, with a whole block as one trial."""
    wrong = blocks * wrong_rate
    if wrong == 0:
        return zero_error_bound(blocks)
    if blocks - wrong < 1e-9:
        return 1.0
    return float(np.quantile(np.random.default_rng(0).beta(wrong + 1, blocks - wrong, 200_000), 0.975))


def _arrays(rows: list[dict], key: str) -> tuple[np.ndarray, np.ndarray]:
    confidence = np.array([r["confidence"] if r["tool"] is not None else -1.0 for r in rows])
    return confidence, np.array([not r[key] for r in rows], dtype=bool)


def operating_point(rows: list[dict], threshold: float, key: str) -> dict:
    """Coverage and wrong rate of the frames tracked at `threshold`. `key` says what counts as right."""
    confidence, wrong = _arrays(rows, key)
    act = confidence >= threshold
    n = int(act.sum())
    point = {"threshold": threshold, "tracked": n, "coverage": n / len(rows), "wrong": int((act & wrong).sum())}
    point["wrong_rate"] = point["wrong"] / n if n else None
    point["wrong_rate_95"] = None
    point["blocks"] = 0
    if n:
        starts = np.arange(0, len(rows), BLOCK)
        tracked = np.add.reduceat(act.astype(int), starts)
        bad = np.add.reduceat((act & wrong).astype(int), starts)
        point["blocks"] = int((tracked > 0).sum())
        pick = np.random.default_rng(0).integers(0, len(starts), (RESAMPLES, len(starts)))
        totals = tracked[pick].sum(1)
        rates = bad[pick].sum(1)[totals > 0] / totals[totals > 0]
        low, high = (float(v) for v in np.percentile(rates, [2.5, 97.5]))
        # Resampling a few blocks with few or no errors understates the upper end.
        point["wrong_rate_95"] = [low, max(high, upper_bound(point["blocks"], point["wrong_rate"]))]
    return point


def choose_threshold(rows: list[dict], max_wrong: float, min_frames: int) -> dict:
    """Lowest threshold whose upper bound on the wrong rate is acceptable. If none is, always hold.

    The acting frames must also come from enough blocks that even an error-free record would meet
    the limit. Without this, a few blocks with few errors give a narrow bootstrap interval.
    """
    sweep = [operating_point(rows, t, "localized") for t in THRESHOLDS]
    ok = [p["threshold"] for p in sweep
          if p["tracked"] >= min_frames and zero_error_bound(p["blocks"]) <= max_wrong and p["wrong_rate_95"][1] <= max_wrong]
    return {
        "threshold": ok[0] if ok else HOLD_ALWAYS,
        "found": bool(ok),
        "rule": f"lowest threshold where the 95% upper bound of the wrong rate is at most {max_wrong} on at least {min_frames} frames "
                f"from at least {math.ceil(math.log(0.025) / math.log(1 - max_wrong))} blocks of {BLOCK}",
        "sweep": sweep,
    }


def report(rows: dict[str, list[dict]], max_wrong: float, min_frames: int, demo_threshold: float) -> dict:
    chosen = choose_threshold(rows["val"], max_wrong, min_frames)
    out = {"chosen": chosen, "splits": {}}
    for split, split_rows in rows.items():
        wrong_tools: dict[str, int] = {}
        for r in split_rows:
            if r["tool"] is not None and r["confidence"] >= chosen["threshold"] and not r["present"]:
                wrong_tools[r["tool"]] = wrong_tools.get(r["tool"], 0) + 1
        out["splits"][split] = {
            "frames": len(split_rows),
            "tool_not_in_frame": operating_point(split_rows, chosen["threshold"], "present"),
            "tool_not_found_at_iou_0.5": operating_point(split_rows, chosen["threshold"], "localized"),
            "wrong_tools": wrong_tools,
            "demo": operating_point(split_rows, demo_threshold, "present"),
            "curve": [operating_point(split_rows, t, "present") for t in THRESHOLDS],
        }
    return out


def plot(result: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 4))
    for split, colour in (("val", "#2a78d6"), ("test", "#d9531e")):
        data = result["splits"][split]
        points = [p for p in data["curve"] if p["tracked"]]
        x = [100 * p["coverage"] for p in points]
        ax.fill_between(x, [100 * p["wrong_rate_95"][0] for p in points], [100 * p["wrong_rate_95"][1] for p in points],
                        color=colour, alpha=0.15, linewidth=0)
        ax.plot(x, [100 * p["wrong_rate"] for p in points], color=colour, linewidth=2,
                label={"val": "validation (video 4)", "test": "test (video 7)"}[split])
        used = data["tool_not_in_frame"]
        if used["tracked"]:
            ax.plot(100 * used["coverage"], 100 * used["wrong_rate"], "o", color=colour, markersize=9, markeredgecolor="white")
    ax.set_xlabel("frames where the arm acts (%)")
    ax.set_ylabel("of those, tool not in the frame (%)")
    found = result["chosen"]["found"]
    ax.set_title("Hold gate: dots mark the threshold chosen on validation" if found
                 else "How often it names a tool that is not there.\nThe rule for the gate is stricter (box at IoU 0.5), and no threshold met it.", fontsize=10, loc="left")
    ax.set_xlim(0, 100)
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def write(rows: dict[str, list[dict]], cfg: dict, out: Path) -> dict:
    result = report(rows, cfg["uncertainty"]["max_wrong_rate"], cfg["uncertainty"]["min_frames"], cfg["uncertainty"]["demo_threshold"])
    (out / "threshold.json").write_text(json.dumps(result["chosen"], indent=2) + "\n")
    (out / "gate_report.json").write_text(json.dumps(result, indent=2) + "\n")
    plot(result, out / "gate_report.png")
    return result


def main() -> None:
    import argparse

    from surgisense.data import load_config

    p = argparse.ArgumentParser(description="Risk and coverage of the hold gate")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--rows", default="evaluation/gate_rows.json")
    p.add_argument("--out", default="evaluation")
    args = p.parse_args()
    result = write(json.loads(Path(args.rows).read_text()), load_config(args.config), Path(args.out))
    print(json.dumps({"threshold": result["chosen"]["threshold"], "threshold_found": result["chosen"]["found"],
                      **{s: {k: v for k, v in d.items() if k != "curve"} for s, d in result["splits"].items()}}, indent=2))


if __name__ == "__main__":
    main()
