"""Tool state and the hold/track rule for the assistant arm."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field


# Joint targets are assistant postures, not surgical motions.
POSES = {
    "grasping retractor": (0.4, -0.6),
    "cadiere forceps": (0.5, 0.8),
    "bipolar forceps": (-0.4, 0.9),
    "force bipolar": (-0.2, 1.1),
    "clip applier": (0.8, 0.3),
    "monopolar curved scissor": (-0.7, 0.5),
    "vessel sealer": (0.2, 1.2),
    "needle driver": (0.6, 0.7),
}


@dataclass
class SurgicalState:
    timestamp: float
    video: str
    frame: int
    tools: list[dict]
    presence: dict
    target: str | None  # the tool `confidence` is about
    confidence: float
    uncertain: bool
    events: list[str] = field(default_factory=list)
    history: list[list[str]] = field(default_factory=list)
    latency_ms: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def tool_names(tools: list[dict]) -> set[str]:
    return {t["name"] for t in tools}


def events_from(prev_names: set[str], curr_names: set[str], prev_uncertain: bool, uncertain: bool) -> list[str]:
    events = [f"entered:{name}" for name in sorted(curr_names - prev_names)]
    events += [f"exited:{name}" for name in sorted(prev_names - curr_names)]
    if uncertain and not prev_uncertain:
        events.append("became_uncertain")
    if (not uncertain) and prev_uncertain:
        events.append("became_confident")
    return events


MIN_SCORE = 0.05  # detections below this are noise


def tools_from(boxes, scores, labels, names: list[str]) -> list[dict]:
    """Detections as the state carries them. A score that is not a number is kept, so that `gate` can refuse it."""
    return [
        {"name": names[int(label)], "score": float(score), "box": [float(v) for v in box]}
        for box, score, label in zip(boxes, scores, labels)
        if not float(score) < MIN_SCORE
    ]


def gate(tools: list[dict], presence: dict[str, float]) -> tuple[str | None, float]:
    """The tool the arm would act on, and how sure we are of it.

    The confidence is the lower of the detection score and the temporal model's probability
    of the same class. Calibration and runtime both use this function. Any value that is not
    a finite number means the model misbehaved, so nothing in that frame is trusted.
    """
    numbers = [t["score"] for t in tools] + list(presence.values())
    if not tools or not all(math.isfinite(v) for v in numbers):
        return None, 0.0
    scored = [(min(t["score"], presence.get(t["name"], 0.0)) if presence else t["score"], t["name"]) for t in tools]
    confidence, name = max(scored, key=lambda s: s[0])
    return name, float(confidence)


def build_state(
    timestamp: float,
    video: str,
    frame: int,
    tools: list[dict],
    presence: dict[str, float],
    threshold: float,
    history: list[list[str]] | None = None,
    prev_uncertain: bool = True,
    latency_ms: dict | None = None,
) -> SurgicalState:
    target, confidence = gate(tools, presence)
    uncertain = target is None or not confidence >= threshold
    tools = sorted(tools, key=lambda t: -t["score"])
    prev = set(history[-1]) if history else set()
    events = events_from(prev, tool_names(tools), prev_uncertain, uncertain)
    hist = list(history or [])
    hist.append(sorted(tool_names(tools)))
    return SurgicalState(
        timestamp=timestamp,
        video=video,
        frame=frame,
        tools=tools,
        presence=presence,
        target=target,
        confidence=confidence,
        uncertain=uncertain,
        events=events,
        history=hist[-8:],
        latency_ms=latency_ms or {},
    )


@dataclass
class Watchdog:
    """Rejects old, duplicate and reordered perception, so the arm can hold.

    The topics are best effort, so frames can drop or arrive out of order, and a crashed
    perception process sends nothing at all. Each run of the perception process has its own
    `session` and numbers its messages. A message is accepted only if

    - it is newer than the last accepted one of its session,
    - its session has not been replaced by a later one (a restart is accepted; what the old
      process still had in flight is not), and
    - it was sent at most `timeout_s` ago, so a delayed backlog in the right order is not
      taken for fresh data. Sender and receiver share a clock here (one machine).

    The state is stale when the last accepted message was sent more than `timeout_s` ago.
    """

    timeout_s: float
    session: str | None = None
    last_seq: int = -1
    last_seen: float | None = None
    rejected: int = 0
    retired: set[str] = field(default_factory=set)

    def accept(self, session: str, seq: int, now: float, age_s: float = 0.0) -> bool:
        if type(seq) is not int:  # NaN compares false with everything and would switch the order check off
            raise TypeError("seq must be an integer")
        old = session in self.retired or (session == self.session and seq <= self.last_seq)
        if old or not -CLOCK_SKEW_S <= age_s <= self.timeout_s:
            self.rejected += 1
            return False
        if self.session is not None and session != self.session:
            self.retired.add(self.session)
        self.session, self.last_seq, self.last_seen = session, seq, now - max(age_s, 0.0)
        return True

    def stale(self, now: float) -> bool:
        return self.last_seen is None or now - self.last_seen > self.timeout_s


CLOCK_SKEW_S = 0.05  # how far ahead of ours the sender's clock may be

HOLD = {"mode": "hold", "tool": None, "joints": None}


def assistant_command(state: dict, threshold: float) -> dict:
    """Track only on a finite confidence at or above the threshold, for a tool with a pose. Otherwise hold."""
    tool, confidence = state["target"], state["confidence"]
    if state["uncertain"] is not False or isinstance(confidence, bool) or not threshold <= confidence <= 1:
        return {**HOLD, "reason": "uncertain"}
    if tool not in POSES:
        return {**HOLD, "reason": "unknown_tool"}
    return {"mode": "track", "tool": tool, "joints": list(POSES[tool]), "reason": "confident"}


class Controller:
    """What the assistant node decides, without ROS: messages in, one command per tick out."""

    def __init__(self, stale_after_s: float, threshold: float):
        self.threshold = threshold
        self.watchdog = Watchdog(timeout_s=stale_after_s)
        self.command = {**HOLD, "reason": "startup", "frame": None}
        self.accepted = 0
        self.invalid = 0

    def on_message(self, data: str, now: float, wall_time: float) -> float | None:
        """Take one context message. Returns its age in seconds if it was accepted.

        A message that cannot be read stops the arm: something upstream is broken.
        """
        try:
            state = json.loads(data)
            command = assistant_command(state, self.threshold)
            age = wall_time - state["published_at"]
            if not self.watchdog.accept(state["session"], state["seq"], now, age):
                return None
            self.command = {**command, "frame": state["frame"]}
        except (ValueError, TypeError, KeyError, AttributeError, OverflowError, RecursionError):
            self.invalid += 1
            self.command = {**HOLD, "reason": "invalid", "frame": None}
            return None
        self.accepted += 1
        return age

    def tick(self, now: float) -> dict:
        if self.watchdog.last_seen is not None and self.watchdog.stale(now):
            return {**HOLD, "reason": "stale", "frame": self.command["frame"]}
        return self.command


class ContextTracker:
    """The state the context node keeps between perception messages.

    `update` turns one perception message (a `SurgicalState` dict as published by the
    perception node) into the next state, carrying history and the previous uncertainty
    flag forward. The ROS node and the offline replay test both go through this.
    """

    def __init__(self, threshold: float):
        self.threshold = threshold
        self.history: list[list[str]] = []
        self.prev_uncertain = True

    def update(self, raw: dict) -> SurgicalState:
        state = build_state(
            raw["timestamp"],
            raw["video"],
            raw["frame"],
            raw["tools"],
            raw["presence"],
            self.threshold,
            self.history,
            self.prev_uncertain,
            raw.get("latency_ms"),
        )
        self.prev_uncertain = state.uncertain
        self.history = state.history
        return state
