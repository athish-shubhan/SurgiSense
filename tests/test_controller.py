"""The assistant's decisions and the arm, without ROS: what moves it, what stops it, and where it ends up."""

import json
import math

import numpy as np
import pytest

from surgisense.context import CLOCK_SKEW_S, POSES, Controller, Watchdog, assistant_command, build_state, gate
from surgisense.sim import ArmSim

NAN = float("nan")
TIMEOUT = 0.25
THRESHOLD = 0.5


def message(seq: int, session: str = "a", sent: float = 100.0, score: float = 0.9, tool: str = "needle driver", presence: float = 0.9) -> str:
    state = build_state(float(seq), "7", seq, [{"name": tool, "score": score, "box": [0, 0, 1, 1]}], {tool: presence}, 0.5)
    return json.dumps({**state.to_dict(), "session": session, "seq": seq, "published_at": sent})


def test_holds_before_the_first_message_then_tracks():
    c = Controller(TIMEOUT, THRESHOLD)
    assert c.tick(0.0)["reason"] == "startup"
    assert c.on_message(message(0), 0.0, 100.1) == pytest.approx(0.1)
    command = c.tick(0.1)
    assert (command["mode"], command["tool"], command["joints"]) == ("track", "needle driver", list(POSES["needle driver"]))


def test_silence_becomes_a_hold():
    c = Controller(TIMEOUT, THRESHOLD)
    c.on_message(message(0), 0.0, 100.0)
    assert c.tick(TIMEOUT)["mode"] == "track"
    assert c.tick(TIMEOUT + 0.01)["reason"] == "stale"


def test_a_restarted_sender_is_accepted_and_the_old_one_stays_out():
    c = Controller(TIMEOUT, THRESHOLD)
    assert c.on_message(message(500, "a"), 0.0, 100.0) is not None
    assert c.on_message(message(0, "b", tool="clip applier"), 0.1, 100.0) is not None  # restart on the same clip
    assert c.on_message(message(501, "a"), 0.1, 100.0) is None  # still in flight from the old process
    assert c.tick(0.1)["tool"] == "clip applier"
    assert c.watchdog.rejected == 1


@pytest.mark.parametrize("seq", [5, 4, 0])
def test_duplicates_and_reordered_messages_are_dropped(seq):
    c = Controller(TIMEOUT, THRESHOLD)
    c.on_message(message(5), 0.0, 100.0)
    assert c.on_message(message(seq, tool="clip applier"), 0.0, 100.0) is None
    assert c.tick(0.0)["tool"] == "needle driver"


def test_a_backlog_in_the_right_order_is_not_fresh():
    c = Controller(TIMEOUT, THRESHOLD)
    for seq in range(20):  # arrives now, in order, but was sent two seconds ago
        assert c.on_message(message(seq, sent=100.0), seq * 0.02, 102.0 + seq * 0.02) is None
        assert c.tick(seq * 0.02)["mode"] == "hold"


def test_the_arm_applies_its_own_threshold_whatever_the_message_claims():
    c = Controller(TIMEOUT, THRESHOLD)
    claim = {**json.loads(message(0)), "confidence": 0.01, "uncertain": False}
    c.on_message(json.dumps(claim), 0.0, 100.0)
    assert c.tick(0.0)["reason"] == "uncertain"


def test_staleness_counts_from_when_the_message_was_sent_not_from_arrival():
    c = Controller(TIMEOUT, THRESHOLD)
    assert c.on_message(message(0, sent=100.0), 10.0, 100.249) is not None
    assert c.tick(10.0)["mode"] == "track"
    assert c.tick(10.01)["reason"] == "stale"


def test_a_message_from_the_future_is_refused():
    c = Controller(TIMEOUT, THRESHOLD)
    assert c.on_message(message(0, sent=100.0 + CLOCK_SKEW_S + 0.01), 0.0, 100.0) is None
    assert c.on_message(message(1, sent=100.0 + CLOCK_SKEW_S / 2), 0.0, 100.0) is not None


@pytest.mark.parametrize("bad", [
    "", "{", "null", "[]", "3", "{}", "[" * 100_000,
    json.dumps({"session": "a", "seq": 6, "published_at": 100.0}),
    json.dumps({"session": "a", "seq": "6", "published_at": 100.0}),
    json.dumps({"session": ["a"], "seq": 6, "published_at": 100.0}),
    json.dumps({**json.loads(message(6)), "confidence": "0.9"}),
    json.dumps({**json.loads(message(6)), "confidence": 10**400, "published_at": 10**400}),
    json.dumps({**json.loads(message(6)), "published_at": 10**400}),
    json.dumps({**json.loads(message(6)), "target": ["needle driver"]}),
])
def test_an_unreadable_message_stops_a_moving_arm_and_the_next_good_one_resumes(bad):
    c = Controller(TIMEOUT, THRESHOLD)
    c.on_message(message(5), 0.0, 100.0)
    assert c.tick(0.0)["mode"] == "track"
    assert c.on_message(bad, 0.01, 100.0) is None
    assert (c.tick(0.01)["reason"], c.invalid) == ("invalid", 1)
    c.on_message(message(7), 0.02, 100.0)
    assert c.tick(0.02)["mode"] == "track"


@pytest.mark.parametrize("published", ["NaN", "Infinity", "-Infinity"])
def test_a_time_that_is_not_a_number_is_not_fresh(published):
    c = Controller(TIMEOUT, THRESHOLD)
    assert c.on_message(message(0).replace("100.0", published), 0.0, 100.0) is None
    assert c.tick(0.0)["mode"] == "hold"


@pytest.mark.parametrize("score,presence", [(NAN, 0.9), (0.9, NAN), (NAN, NAN), (math.inf, 0.9), (0.9, math.inf)])
def test_a_broken_model_output_holds(score, presence):
    c = Controller(TIMEOUT, THRESHOLD)
    c.on_message(message(0, score=score, presence=presence), 0.0, 100.0)
    assert c.tick(0.0)["mode"] == "hold"


def test_a_state_that_claims_certainty_with_a_broken_confidence_holds():
    for confidence in (NAN, math.inf, 5.0, True, 10**400):
        assert assistant_command({"target": "needle driver", "confidence": confidence, "uncertain": False}, 0.0)["mode"] == "hold"


def test_gate_takes_the_best_tool_after_presence_not_before():
    tools = [{"name": "needle driver", "score": 0.9, "box": []}, {"name": "clip applier", "score": 0.6, "box": []}]
    assert gate(tools, {"needle driver": 0.1, "clip applier": 0.8}) == ("clip applier", 0.6)
    assert gate([], {"needle driver": 0.9}) == (None, 0.0)


@pytest.mark.parametrize("backend", ["mujoco", "kinematic"])
@pytest.mark.parametrize("tool", POSES)
def test_every_pose_is_reached_and_held(backend, tool):
    sim = ArmSim(backend=backend)
    for _ in range(100):  # two seconds at 50 Hz
        q = sim.step(list(POSES[tool]), n=2)
    np.testing.assert_allclose(q, POSES[tool], atol=0.05)
    for _ in range(100):
        held = sim.step(None, n=2)
    np.testing.assert_allclose(held, q, atol=0.02)


@pytest.mark.parametrize("backend", ["mujoco", "kinematic"])
def test_a_hold_in_mid_motion_brakes_and_returns_to_where_it_was_asked_to_stop(backend):
    sim = ArmSim(backend=backend)
    for _ in range(5):
        stop = sim.step([0.8, 1.2], n=2)
    assert 0.02 < stop[0] < 0.78  # really on its way
    path = np.array([sim.step(None, n=2) for _ in range(150)])
    assert np.abs(path - stop).max() < 0.2  # a moving arm cannot stop at once
    np.testing.assert_allclose(path[-1], stop, atol=0.02)
    if backend == "mujoco":
        assert np.abs(path - stop).max() > 0  # the physics runs during a hold; nothing is frozen


def test_an_extreme_target_stays_inside_the_joint_limits():
    sim = ArmSim(backend="mujoco")
    for _ in range(200):
        q = sim.step([50.0, -50.0], n=2)
    assert abs(q[0]) < 2.05 and abs(q[1]) < 2.55


@pytest.mark.parametrize("seq", [float("nan"), 2.0, "3", True, None])
def test_a_sequence_number_must_be_an_integer(seq):
    with pytest.raises(TypeError):
        Watchdog(timeout_s=1.0).accept("s", seq, 0.0)
