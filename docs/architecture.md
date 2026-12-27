# Architecture

Clips go to a frame index. A stride-16 detector and a frozen MobileNet pool read those frames. The pool feeds a linear presence head and a GRU. Detections and presence become one state. ROS 2 carries that state to a two-link arm.

```mermaid
flowchart LR
  clips[SurgVU public clips] --> frames[Frame index]
  frames --> det[Stride-16 detector]
  frames --> feats[Frozen MobileNet features]
  feats --> frameHead[Frame presence]
  feats --> gru[GRU presence]
  det --> state[Surgical state]
  gru --> state
  state --> topics[ROS 2 topics]
  topics --> arm[MuJoCo or kinematic arm]
```

## Perception

`ToolDetector` keeps `mobilenet_v3_small` `features[:6]` (stride 16, 40 channels) and a small conv head: objectness, class, one box. At the 256×320 training size the grid is 16×20. On these clips, no two ground-truth boxes land in the same cell.

The trunk starts from ImageNet weights and is fine-tuned with the head. A second, frozen MobileNet pool (576-d) is only for presence. The recorded runs kept the augmented detector (higher validation mAP) and the 16-frame GRU (higher validation macro-F1). See `docs/research.md`.

A COCO Faster R-CNN with a MobileNet-V3-320 FPN took about 4 to 7 seconds per training step on this machine, so it was not trained. Detection metrics use the 320×256 boxes. Overlays multiply them back onto the 640×512 frame.

## Context and the arm

`SurgicalState` is a dataclass: time, clip, frame, tools, presence, confidence, uncertain flag, events, a short history, and optional latency. Confidence is the minimum of the top detection score and the temporal probability of that class. Calibration and runtime get it from one function, `gate()` in `surgisense.context`, so they cannot disagree. A value that is not finite means hold. On the validation clip no threshold met the error rule, so `evaluation/threshold.json` holds on every frame; the demo passes 0.35 explicitly.

`/surgical/perception`, `/surgical/context`, and `/surgical/assistant` are best-effort `std_msgs/String` topics. The nodes are separate processes. Every message carries a session id, a sequence number and a publish time. `Watchdog` uses them to drop old frames and to hold on late ones, and `Controller` turns messages into arm commands. Neither imports ROS, so `simulate` and the tests use the same classes. CycloneDDS is bound to `lo0` (`ros2/cyclonedds.xml`).

The arm is the MuJoCo model in `surgisense.sim` when that package imports. Otherwise a kinematic model steps the same two joints, and the output names the backend. The MuJoCo joints are critically damped position servos in radians, solved with the implicit integrator. On a hold the target becomes the joint position at that moment: the arm brakes, overshoots a little and returns to it.

## Hold rules

The arm holds when:

- no message has arrived yet;
- the last accepted message was sent more than 0.25 s ago, or a message is that old when it arrives;
- the confidence is below the arm's own threshold, or is not a finite number (the message's `uncertain` flag alone never moves it);
- a message to the arm cannot be read. (An unreadable camera message is dropped, so the arm holds once 0.25 s have passed.)

A message that is out of order, or from a session that has been replaced, is dropped. A restarted camera process starts a new session and is accepted. Age counts from `published_at`, which the perception node sets when it sends, not when the frame was captured. [ADR 0001](adr/0001-control-loop-and-watchdog.md) explains the design.

Age is the difference between two wall clocks, so it is only meaningful when sender and arm run on one machine or on synchronised clocks. An age down to -0.05 s is accepted as 0; anything more negative is refused. A sender clock that runs ahead hides that much real delay.
