# ADR 0001: Fixed-rate control loop with a perception watchdog

Status: accepted; rules tightened 24 Dec 2026

## Context

The assistant node used to step the arm once per incoming `/surgical/context` message. The arm and perception therefore shared one clock. If perception stopped, simulated time stopped too. That made one failure untestable and hid it: on a real controller the arm keeps servoing toward its last target after the vision process dies.

The topics are best effort (`KEEP_LAST 20`). Frames can drop, and nothing prevents a late frame from overwriting a newer one. The context node keeps a tool history and enter/exit events, which assume frames arrive in order.

## Options

1. Keep message-driven stepping and add a timeout check inside the callback. A timeout check that only runs when a message arrives cannot fire when messages stop.
2. Use ROS 2 QoS deadline and liveliness events on the subscription. These are the standard mechanism. Their support differs by RMW and by rclpy version, and this repo runs CycloneDDS on macOS through a conda ROS build. The arm would still need its own clock.
3. Run the arm on its own timer. Messages only update the target. A small watchdog decides each tick whether the latest command can be used.

## Decision

Option 3. `ros2/assistant_node.py` steps the arm at 50 Hz (`--control-hz`). Each MuJoCo step covers one control period (two 10 ms substeps). Each tick the arm:

- holds before the first accepted message,
- holds when the latest context says `uncertain`, or its confidence is below the arm's own `--threshold`,
- holds when the last accepted message was sent more than `--stale-after` seconds ago (0.25 s by default, about four frames at the 15 Hz replay rate),
- holds when the newest message was already older than that when received, so a backlog delivered in order does not count as fresh,
- holds when the confidence is not finite,
- otherwise moves toward the posture of the top tool.

`surgisense.context.Watchdog` holds the rule. It is plain Python, so it has unit tests without ROS. Both the context node and the assistant drop a frame unless its sequence number is newer than the last accepted one of the same session. A new session id means perception restarted: it is accepted, and late frames from the old session are dropped. The context node logs and ignores a message it cannot read, so the arm's timeout takes over; the assistant holds at once.

## Consequences

- Fault injection is possible: `perception_node.py --stall-after N --stall-seconds S` goes silent mid-run, and `--swap-every K` reverses frame pairs. `PYTHONPATH=src .venv/bin/python -m surgisense simulate --stall-after 300` does the same stall without ROS. The rules have unit tests. The current version has not been run under ROS.
- An earlier ROS run on one Mac had seven silences of 250 to 313 ms at a 67 ms frame period, so ordinary scheduling jitter can trigger the 0.25 s timeout.
- A hold brakes the arm and does not stop it instantly. The earlier claim that no joint moved during a hold was true only because the simulation was frozen.
- The tick log grows with wall time, not with frames. It is written once at shutdown. The old node rewrote the whole log on every message, which is quadratic in run length.
- 0.25 s is a guess sized to the replay rate, not a clinical number. A real system would derive it from the camera rate and the stopping distance of the arm.
- QoS deadline events (option 2) would complement this and could replace the hand-written timeout on a ROS build where they are reliable. That has not been tested here.
