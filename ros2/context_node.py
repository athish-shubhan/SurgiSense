"""Subscribe to perception, add uncertainty, events, and history."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from surgisense.context import ContextTracker, Watchdog


def main() -> None:
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
    from std_msgs.msg import String

    qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=20)

    p = argparse.ArgumentParser()
    p.add_argument("--threshold", type=float)
    args = p.parse_args()
    threshold = args.threshold
    if threshold is None:
        threshold = json.loads(Path("evaluation/threshold.json").read_text())["threshold"]

    rclpy.init()
    node = Node("context", enable_rosout=False, start_parameter_services=False)
    pub = node.create_publisher(String, "/surgical/context", qos)

    tracker = ContextTracker(threshold)
    # Ordering only. The history and enter/exit events assume frames in order.
    order = Watchdog(timeout_s=float("inf"))

    invalid = 0

    def on_msg(msg: String) -> None:
        nonlocal invalid
        try:
            raw = json.loads(msg.data)
            envelope = {key: raw[key] for key in ("session", "seq", "published_at")}
            if not order.accept(raw["session"], raw["seq"], 0.0):
                return
            state = tracker.update(raw)
        except (ValueError, TypeError, KeyError, AttributeError, OverflowError, RecursionError) as exc:
            # Nothing is forwarded, so the assistant holds once its timeout passes.
            invalid += 1
            node.get_logger().error(f"unreadable perception message {invalid}: {type(exc).__name__}: {exc}")
            return
        out = String()
        out.data = json.dumps({**state.to_dict(), **envelope, "context_rejected": order.rejected})
        pub.publish(out)
        print(f"context frame {state.frame} uncertain={state.uncertain} conf={state.confidence:.2f}", flush=True)

    node.create_subscription(String, "/surgical/perception", on_msg, qos)
    from rclpy.executors import ExternalShutdownException

    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
