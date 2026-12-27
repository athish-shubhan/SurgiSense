# SurgiSense

Research and simulation only. This is not a clinical device and has not been evaluated on patients or in an operating room.

SurgiSense finds surgical tools in endoscopic video, decides which tool it is looking at, and tells a small simulated arm whether to act or hold still. The project asks one question: **when is the vision confident enough to let the arm move?**

![Replay of the test-clip log](evaluation/replay.gif)

*230 frames of the held-out clip. Left: detected boxes. Top right: confidence against the demo threshold of 0.35, shaded where the arm holds. Bottom right: which tools the temporal model sees. The SurgVU video itself is not shown, so boxes are drawn on an empty frame. The log acts on 417 frames, the table below on 410, because `infer` decodes the video itself.*

## Result: no safe threshold was found, so the arm always holds

The arm may act only above a confidence threshold chosen on a validation clip. An action is wrong if the named tool is not found where the detector says it is (IoU 0.5). A threshold passes if the upper end of the 95% interval of that error rate is at most 10%, on at least 30 frames from at least 36 blocks of 30 frames.

**No threshold passed.** At 0.35, 20.3% of validation actions are wrong. The validation clip also has only 18 blocks, and even an error-free record needs 36 to show a rate under 10%, so this clip could not have approved any threshold. The calibrated gate therefore holds on every frame, and the target of acting on at least 20% of the held-out clip was missed. (The 10% limit and the 30 frames were fixed before the run. The 36 blocks and the wider intervals were added after it, because the first version accepted a few correct frames as proof. The outcome was the same.)

The demo uses 0.35 so that there is something to watch. **0.35 was not found by the rule and is not a safe setting.** This is how often it names a tool that is not in the picture at all, an easier test than the rule's:

| clip | frames the arm acts on | it names a tool that is not there | 95% interval |
| --- | --- | --- | --- |
| validation (video 4) | 350 of 512 | 1.1% | 0 to 20.6% |
| held out (video 7) | 410 of 871 | **21.5%** | 6.2 to 40.6% |

The 1.1% looks safe and is not evidence of safety. The tool the gate names is in the picture on 96% of all validation frames, and the needle driver is there on 469 of 469 frames where it is chosen, so naming it there cannot be wrong. On video 7 it is there on 0 of 126, and 85 of the 88 wrong actions name it. A clip where the wrong answer happens to be right cannot reveal this error. The 88 are not independent either: 63 fall in one stretch of 90 frames, which is why the interval is wide. Video 4 also made every other choice, so 1.1% is optimistic.

![Error rate against how often the arm acts](evaluation/gate_report.png)

`PYTHONPATH=src .venv/bin/python -m surgisense gate-report` rebuilds this from the committed per-frame rows in a few seconds, with no video, GPU or model.

## Temporal model

A 16-frame GRU beat a single-frame linear head on the held-out clip (macro-F1 0.515 against 0.352). Its main failure, on 871 frames: it reports cadiere forceps on 579 (linear head: 179) and needle driver on 104 (linear head: 9), and neither is ever there. Detector, combining and speed results: [docs/research.md](docs/research.md) and [evaluation/report.md](evaluation/report.md).

## How the arm is kept from moving on bad input

The arm runs on its own 50 Hz clock. It applies the threshold itself and holds when no usable message was sent within the last 0.25 s, the confidence is low or not a number, or a message cannot be read ([all rules](docs/architecture.md#hold-rules)). One shared clock is assumed; an age down to -0.05 s counts as 0. In the simulated run it moved at most 0.16 rad while braking and was back within a second.

The same classes run inside three ROS 2 nodes (`ros2/`). **The ROS version has not been run since this control code was rewritten**: there is no ROS on the machine used. What is measured here is the simulation without ROS.

## Run it

Python 3.12. The tests need no video, GPU or ROS:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest
export PYTHONPATH=src PYTORCH_ENABLE_MPS_FALLBACK=1
.venv/bin/python -m surgisense simulate --name stall --stall-after 300   # camera cut for 2 s
```

The public clips (164 MB) refused downloads on 24 December 2026 (HTTP 403). [How to repeat the measurements](docs/research.md#repeating-the-measurements).

## Data

[SurgVU](https://storage.googleapis.com/isi-surgvu/cat1_test_set_public.zip) publishes seven tool clips at 1 fps, split by video, so no frame is in two splits: train on videos 1, 2, 3, 5, 6 (3795 frames), validate on 4 (512), test on 7 (871).

The dataset belongs to its authors: A. Zia, M. Berniker, R. Nespolo, X. Zhang, C. Perreault et al., "Surgical Visual Understanding (SurgVU) Dataset", arXiv:2501.09209, 2025. No licence text was found with the download, so check the terms with them before reusing the data or the checkpoints trained on it. This repository contains no video or frames.

## Limits

- **One validation clip and one test clip, and they share no tools.** A threshold cannot be calibrated well on two tools and trusted on four others. Leave-one-video-out would be the next experiment; it needs 14 training runs and was not done.
- **Video 7 is no longer unseen.** Its results were known before the gate rule was written. The rule was not tuned on it, but it is not a fresh test.
- Vessel sealer appears only in the test clip (13 boxes), so neither detector could learn it.
- The postures are labels for the simulator, not surgical motions, and the arm touches nothing.
