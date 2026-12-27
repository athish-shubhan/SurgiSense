# SurgiSense evaluation

Test clip is video 7. Validation clip is video 4. Metrics below are computed from the trained checkpoints.

## Detection

| model | val mAP@0.5 | test mAP@0.5 | test mAP@0.5:0.95 | test F1 @ score 0.5 |
| --- | --- | --- | --- | --- |
| baseline | 0.286 | 0.304 | 0.083 | 0.227 |
| aug | 0.321 | 0.241 | 0.061 | 0.176 |

Validation AP@0.5 by class. Selection uses the mean of these, so a class at 0 for both models leaves one class deciding:

- baseline: cadiere forceps 0.000, needle driver 0.572
- aug: cadiere forceps 0.000, needle driver 0.641

## Temporal presence

| model | val macro-F1 | test macro-F1 | test segment IoU | pred flicker | gt flicker |
| --- | --- | --- | --- | --- | --- |
| frame | 0.982 | 0.352 | 0.194 | 0.053 | 0.004 |
| best | 0.986 | 0.515 | 0.239 | 0.019 | 0.004 |

## Temporal gating of the selected detector

Selected detector: `aug`.

- ungated test mAP@0.5: 0.241
- score × temporal probability, test mAP@0.5: 0.226
- drop boxes whose temporal probability is below 0.5, test mAP@0.5: 0.191

Macro-F1 averages over the tools that occur in the clip. Frames where a model reported a tool that never occurs:

- frame: cadiere forceps 179, needle driver 9
- best: cadiere forceps 579, force bipolar 12, needle driver 104

## Hold gate

Threshold from validation: 1.010, which holds on every frame: no threshold met the rule.
Rule: lowest threshold where the 95% upper bound of the wrong rate is at most 0.1 on at least 30 frames from at least 36 blocks of 30. For this choice, wrong means the named tool was not found at IoU 0.5.

| clip | frames | arm acts on | tool not in the frame | 95% interval |
| --- | --- | --- | --- | --- |
| val | 512 | 0 (0.000) | 0 (n/a) | n/a |
| test | 871 | 0 (0.000) | 0 (n/a) | n/a |

The recorded demo uses 0.35 instead, to show the arm moving. On the test clip that setting acts on 410 frames and names a tool that is not there on 88 of them (0.215, 95% interval 0.062 to 0.406).

![Risk and coverage](gate_report.png)

## Error analysis

All 1584 ground-truth boxes of the test clip, each counted once (IoU 0.5, score at least 0.05).

| tool | right tool | found, wrong name | missed |
| --- | --- | --- | --- |
| bipolar forceps | 528 | 207 | 132 |
| clip applier | 4 | 96 | 41 |
| monopolar curved scissor | 408 | 2 | 153 |
| vessel sealer | 0 | 13 | 0 |

| condition | missed | boxes | miss rate |
| --- | --- | --- | --- |
| touches border | 16 | 101 | 0.158 |
| not at border | 310 | 1483 | 0.209 |
| under 32 px | 8 | 13 | 0.615 |
| at least 32 px | 318 | 1571 | 0.202 |
| motion over 15 | 112 | 540 | 0.207 |
| motion up to 15 | 214 | 1042 | 0.205 |

Green boxes in `evaluation/failure_cases/` are ground truth. Red boxes are predictions with score at least 0.2.

This is a research and simulation prototype. It is not clinically validated and it does not perform surgery.
