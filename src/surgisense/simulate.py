"""Run the recorded inference log through the assistant's controller and the arm, on a simulated clock.

This is the ROS demo without ROS: perception sends one message per frame at 15 Hz, the assistant
steps the arm at 50 Hz, and both use the classes the ROS nodes use. Topics, scheduling jitter and
dropped messages are not simulated.

    python -m surgisense simulate --name stall --stall-after 300 --stall-seconds 2
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from surgisense.context import ContextTracker, Controller
from surgisense.sim import ArmSim

CONTROL_HZ = 50


def run(rows: list[dict], threshold: float, rate: float = 15.0, stale_after: float = 0.25,
        stall_after: int | None = None, stall_seconds: float = 0.0, backend: str = "auto") -> dict:
    """Returns one record per control tick."""
    tracker, controller, sim = ContextTracker(threshold), Controller(stale_after, threshold), ArmSim(backend=backend)
    sent_at = [i / rate + (stall_seconds if stall_after is not None and i >= stall_after else 0.0) for i in range(len(rows))]
    substeps = round(1 / CONTROL_HZ / sim.timestep)
    ticks, nxt = [], 0
    for k in range(int(sent_at[-1] * CONTROL_HZ) + CONTROL_HZ // 2):
        now = k / CONTROL_HZ
        while nxt < len(rows) and sent_at[nxt] <= now:
            state = tracker.update(rows[nxt]["state"]).to_dict()
            message = json.dumps({**state, "session": "simulate", "seq": nxt, "published_at": sent_at[nxt]})
            controller.on_message(message, now, now)
            nxt += 1
        command = controller.tick(now)
        q = sim.step(command["joints"], n=substeps)
        ticks.append({"t": round(now, 3), "frame": command["frame"], "mode": command["mode"], "tool": command["tool"],
                      "reason": command["reason"], "q": [round(float(v), 5) for v in q]})
    return {"backend": sim.backend, "messages_accepted": controller.accepted, "ticks": ticks}


def summarize(result: dict, tracker_rows: int) -> dict:
    ticks = result["ticks"]
    q = np.array([t["q"] for t in ticks])
    held = np.array([t["mode"] == "hold" for t in ticks])
    # How far the arm moves after a hold begins, and where it ends: it brakes, then returns to where it was told to stop.
    travel, rest, start = [], [], None
    for i in range(1, len(ticks)):
        if held[i] and not held[i - 1]:
            start = i
        if start is not None and (i + 1 == len(ticks) or not held[i + 1]):
            travel.append(float(np.abs(q[start : i + 1] - q[start - 1]).max()))
            if i - start >= CONTROL_HZ:
                rest.append(float(np.abs(q[i] - q[start - 1]).max()))
            start = None
    reasons: dict[str, int] = {}
    for t in ticks:
        reasons[t["reason"]] = reasons.get(t["reason"], 0) + 1
    return {
        "backend": result["backend"], "frames": tracker_rows, "messages_accepted": result["messages_accepted"],
        "ticks": len(ticks), "ticks_by_reason": reasons, "holds_after_tracking": len(travel),
        "max_travel_after_hold_rad": round(max(travel, default=0.0), 4),
        "max_offset_after_1s_hold_rad": round(max(rest, default=0.0), 4),
    }


def plot(ticks: list[dict], path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = [k["t"] for k in ticks]
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.fill_between(t, 0, 1, where=[k["mode"] == "hold" for k in ticks], transform=ax.get_xaxis_transform(), color="0.88", linewidth=0, label="hold")
    ax.plot(t, [k["q"][0] for k in ticks], color="#2a78d6", label="joint 1")
    ax.plot(t, [k["q"][1] for k in ticks], color="#d9531e", label="joint 2")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("joint angle (rad)")
    ax.set_title(title, fontsize=10, loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=8, frameon=False, ncols=3, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    import argparse

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--log", type=Path, default=Path("evaluation/inference/predictions.jsonl"))
    p.add_argument("--summary", type=Path, default=Path("evaluation/inference/summary.json"), help="where infer wrote the threshold it used")
    p.add_argument("--out", type=Path, default=Path("evaluation/simulation"))
    p.add_argument("--name", default="nominal")
    p.add_argument("--stall-after", type=int, help="perception goes silent after this many frames")
    p.add_argument("--stall-seconds", type=float, default=2.0)
    p.add_argument("--backend", default="auto", choices=["auto", "mujoco", "kinematic"])
    args = p.parse_args()
    if not args.log.exists():
        raise SystemExit(f"missing {args.log}. Run infer first.")
    rows = [json.loads(line) for line in args.log.read_text().splitlines() if line.strip()]
    threshold = json.loads(args.summary.read_text())["threshold"]
    result = run(rows, threshold, stall_after=args.stall_after, stall_seconds=args.stall_seconds, backend=args.backend)
    summary = {"threshold": threshold, "stall_after": args.stall_after,
               "stall_seconds": args.stall_seconds if args.stall_after is not None else 0, **summarize(result, len(rows))}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.name}.json").write_text(json.dumps(summary, indent=2) + "\n")
    plot(result["ticks"], args.out / f"{args.name}.png", f"Assistant arm ({result['backend']}), threshold {threshold}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
