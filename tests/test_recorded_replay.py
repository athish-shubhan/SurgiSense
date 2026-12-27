"""Run the committed inference log through the context, controller and arm code. No model, no ROS, no dataset."""

import json
from pathlib import Path

import numpy as np
import pytest

from surgisense.context import POSES, ContextTracker, assistant_command
from surgisense.simulate import run, summarize

EVALUATION = Path(__file__).resolve().parent.parent / "evaluation"


@pytest.fixture(scope="module")
def rows():
    return [json.loads(line) for line in (EVALUATION / "inference/predictions.jsonl").read_text().splitlines()]


@pytest.fixture(scope="module")
def threshold():
    return json.loads((EVALUATION / "inference/summary.json").read_text())["threshold"]


def test_context_node_reaches_the_commands_infer_logged(rows, threshold):
    tracker = ContextTracker(threshold)
    commands = [assistant_command(tracker.update(r["state"]).to_dict(), 0.0) for r in rows]
    assert commands == [r["command"] for r in rows]
    modes = [c["mode"] for c in commands]
    assert (len(modes), modes.count("track"), modes.count("hold")) == (871, 417, 454)


@pytest.mark.parametrize("name", ["nominal", "stall"])
def test_published_simulation_summaries_are_reproduced(rows, threshold, name):
    published = json.loads((EVALUATION / f"simulation/{name}.json").read_text())
    result = run(rows, threshold, stall_after=published["stall_after"], stall_seconds=published["stall_seconds"], backend="mujoco")
    for key, value in summarize(result, len(rows)).items():
        assert value == (pytest.approx(published[key], abs=1e-3) if isinstance(value, float) else published[key]), key


def test_the_arm_gets_to_the_pose_it_is_sent_to(rows, threshold):
    ticks = run(rows, threshold, backend="mujoco")["ticks"]
    reached = 0
    for i in range(50, len(ticks)):
        window = ticks[i - 50 : i]
        if len({t["tool"] for t in window}) == 1 and window[0]["mode"] == "track":  # one target for a second
            np.testing.assert_allclose(window[-1]["q"], POSES[window[-1]["tool"]], atol=0.05)
            reached += 1
    assert reached > 100


def test_a_silent_camera_stops_the_arm_within_the_timeout(rows, threshold):
    start = next(i for i in range(300, 871) if rows[i - 1]["command"]["mode"] == "track")
    ticks = run(rows, threshold, stall_after=start, stall_seconds=2.0, backend="mujoco")["ticks"]
    last_message = (start - 1) / 15
    during = [t for t in ticks if last_message + 0.25 + 0.021 < t["t"] < start / 15 + 2.0]
    assert len(during) > 80 and {t["reason"] for t in during} == {"stale"}
    after = [t for t in ticks if t["t"] > start / 15 + 2.1]
    assert "stale" not in {t["reason"] for t in after[:-30]}
