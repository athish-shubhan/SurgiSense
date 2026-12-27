# Experiment records

Each training script writes `experiments/<id>/record.json` and `record.md`. The numbers below are copied from those records and from `evaluation/results.json`. Test metrics are not inside the training records, because the training scripts do not look at video 7 except to cache features.

The training runs are from September 2026 and were not repeated. Hardware: Python 3.10.14, PyTorch 2.14.0, macOS arm64, MPS available. The baseline detector process reported MPS unavailable and trained on CPU.

## 20260930-024057-baseline

Hypothesis: a frame-wise stride-16 detector, without augmentation, localizes tools on a held-out clip.

Configuration: 8 epochs, batch 8, seed 7, no flip or color jitter, device CPU. Wall time 62.2 min.

Validation mAP@0.5 by epoch: 0.198, 0.226, 0.243, 0.226, 0.231, 0.282, 0.286, 0.286. Best is epoch 7, 0.286. Final training loss 0.280.

Test mAP@0.5, measured later by `evaluate` on MPS: 0.304. Test mAP@0.5:0.95: 0.083.

Checkpoint: `checkpoints/detector_baseline_best.pt`.

## 20260930-034326-aug

Hypothesis: horizontal flip and photometric jitter improve validation mAP@0.5.

Configuration: same schedule, augmentation on, device MPS. Wall time 38.9 min.

Validation mAP@0.5 by epoch: 0.242, 0.205, 0.283, 0.315, 0.305, 0.321, 0.301, 0.309. Best is epoch 6, 0.321. Final training loss 0.383.

Test mAP@0.5: 0.241. Test mAP@0.5:0.95: 0.061.

The hypothesis holds on the validation clip and fails on the test clip. The selected checkpoint is still this one, because selection is validation mAP@0.5. Checkpoint: `checkpoints/detector_aug_best.pt`.

## 20260930-042508-temporal

Hypothesis: a GRU over frozen frame features beats a linear frame classifier on tool presence.

Feature extraction: 96.7 s for train, validation, and test. Frame-head validation macro-F1: 0.491. GRU window 4: 0.422. GRU window 16: 0.493. Window 16 is `checkpoints/temporal_best.pt`.

These validation numbers average over the tools that occur or were predicted (four here), so a tool predicted by mistake counts as 0. `evaluate` now averages over the tools in the clip and lists false alarms on the others separately: validation 0.982 and 0.986, test 0.352 (frame head) and 0.515 (window 16). The ranking is the same. Test predicted flicker: 0.053 and 0.019. Window 4 was not evaluated on the test clip, and its checkpoint is no longer kept.

## Independent CPU re-check (2026-11-05)

The two committed detector checkpoints were re-scored on a fresh download of the clips, on a different machine:
Linux x86_64, CPU only, Python 3.11, PyTorch 2.14.0 from PyPI. Preprocessing gave the same split sizes
(3795 / 512 / 871 frames).

```
python -m surgisense download && python -m surgisense preprocess
python -m surgisense evaluate --detectors-only        # 1 min 23 s wall on this CPU
```

| detector | val mAP@0.5 recorded (MPS) → CPU | test mAP@0.5 recorded (MPS) → CPU | test mAP@0.5:0.95 recorded → CPU |
| --- | --- | --- | --- |
| baseline | 0.286 → 0.290 | 0.304 → 0.300 | 0.083 → 0.083 |
| aug | 0.321 → 0.326 | 0.241 → 0.244 | 0.061 → 0.063 |

Every value is within 0.005 of the recorded one. The conclusions hold: augmentation wins on validation and
loses on the test clip, and vessel sealer AP@0.5 is 0 for both. The cause of the small gap (MPS vs CPU
kernels, or JPEG decoding on a different OpenCV build) was not isolated. The temporal and GRU numbers were not
re-checked, because the sandbox could not download the ImageNet MobileNetV3 weights that feature extraction
needs. The recorded figures above are unchanged.

## Evaluation, gate and arm (2026-12-24)

Python 3.12, PyTorch 2.14.0, MPS, the September checkpoints. `evaluate` reproduced the recorded mAP values above to three decimals.

- **Gate** (`evaluation/gate_report.json`, `threshold.json`): no threshold met the rule. See `docs/research.md`.
- **Inference** (`evaluation/inference/summary.json`): `infer --threshold 0.35`, 22.5 ms per frame, 863 timed frames, 417 track and 454 hold.
- **Arm** (`evaluation/simulation/`): `simulate` on that log with MuJoCo, without ROS. `nominal.json` is an uninterrupted run; `stall.json` cuts the camera for two seconds after frame 300.

Earlier ROS 2 recordings were removed. They came from the arm model with the two faults described in `docs/decisions.md`, and ROS was not available to record them again.
