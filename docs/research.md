# SurgiSense study

Question: on a leakage-safe split of real endoscopic clips, can a small detector localize surgical tools, and does a short temporal model improve tool presence enough to change an uncertainty-gated assistant?

The answer from this machine is mixed. The detector learns the tools it sees. The temporal model improves presence on the held-out clip and reduces flicker. The augmentation that wins validation does not win the test clip. Gating detections with the temporal score does not raise detection mAP. No confidence threshold was safe enough on the validation clip to let the arm act, and the held-out clip shows that caution was right.

## Data

Source: SurgVU public tool clips, direct download, seven videos at 1 fps, 640×512, COCO boxes. The 344 GB full archive was not downloaded. Case-level step and tool tables in the label zip use case ids that are not these seven clips, so they are not training targets.

5178 annotated frames, 11323 boxes, 0 corrupt frames. Eight tool names occur. Stapler, hook, tip-up, bipolar dissector, prograsp, and suction have no boxes in this release.

| split | videos | frames | boxes |
| --- | --- | --- | --- |
| train | 1, 2, 3, 5, 6 | 3795 | 8245 |
| validation | 4 | 512 | 1494 |
| test | 7 | 871 | 1584 |

Validation boxes are only cadiere forceps (512) and needle driver (982). Test boxes are bipolar forceps (867), monopolar curved scissor (563), clip applier (141), and vessel sealer (13). Vessel sealer is absent from train and validation. Clip applier has 117 training boxes. Grasping retractor and force bipolar appear in training and in neither validation nor test.

Video-level splitting prevents frame leakage. It also makes validation mAP a score on two tools that the test clip does not contain. That is a property of this seven-clip release, and the numbers below keep the two splits separate.

## Method

Detector: MobileNetV3-Small, cut at stride 16 (40 channels), then a 3×3 layer to 128 channels and a 1×1 head for objectness, class, and one box. Focal objectness, cross-entropy on occupied cells, CIoU boxes. ImageNet initialization. AdamW, trunk learning rate 1e-4, head 1e-3, cosine schedule, gradient clip 1, 8 epochs, batch 8, seed 7. Input is 320×256. Metrics are at that resolution. A Faster R-CNN MobileNet-V3-320-FPN step on this machine took about 4 to 7 seconds, which is why that model was not trained.

Ablation: the same schedule with and without horizontal flip and photometric jitter.

Temporal model: a frozen MobileNetV3-Small pool (576-d) and either a linear classifier or a GRU (hidden 128) over 4 or 16 frames. Binary cross-entropy with positive class weights. The GRU with the higher validation macro-F1 is kept. Feature extraction took 96.7 seconds.

Uncertainty: confidence is the minimum of the top detection score and the temporal probability of that class. The threshold is the lowest value on the validation clip where the 95% upper bound of the error rate is at most 10%, on at least 30 frames. After the run (25 Dec) one condition was added: the frames must come from at least 36 blocks, and the upper end of every interval is now at least the exact binomial bound with a whole block as one trial (with no errors, 1 - 0.025^(1/blocks)), because a bootstrap over a few blocks with few errors is far too narrow. Validation has 18 blocks, so it cannot pass. An error here means the named tool was not found at IoU 0.5. The lower end is a bootstrap over blocks of 30 consecutive frames, because neighbouring frames are nearly copies. That leaves only 18 blocks in validation and 30 in the test clip, and the lowest of 19 thresholds is taken without a correction for having tried several, so the intervals are rough. If no value qualifies, the gate always holds. Below the threshold the assistant holds; at or above it, it commands a fixed posture for the top tool. Those postures are not surgical motions.

## Detection

| model | val mAP@0.5 | test mAP@0.5 | test mAP@0.5:0.95 | test F1 at score 0.5 |
| --- | --- | --- | --- | --- |
| no augmentation | 0.286 | 0.304 | 0.083 | 0.227 |
| flip and color jitter | 0.321 | 0.241 | 0.061 | 0.176 |

No-augmentation training ran on CPU because MPS was not available in that process (`experiments/20260930-024057-baseline`, 62.2 min, best validation mAP@0.5 0.286 at epoch 7). Augmented training ran on MPS (`experiments/20260930-034326-aug`, 38.9 min, best validation mAP@0.5 0.321 at epoch 6). Evaluation reloads both checkpoints on MPS.

Test AP@0.5 by class, classes with at least one test box:

| class | boxes | no augmentation | augmented |
| --- | --- | --- | --- |
| bipolar forceps | 867 | 0.564 | 0.570 |
| monopolar curved scissor | 563 | 0.581 | 0.374 |
| clip applier | 141 | 0.072 | 0.022 |
| vessel sealer | 13 | 0.000 | 0.000 |

Augmentation raised validation mAP, which is the selection rule, and lowered test mAP. The drop is concentrated on the monopolar curved scissor and the clip applier. Vessel sealer is undetected by both models. On validation the needle driver alone decided the choice, because cadiere AP is about 0 for both. Bipolar forceps is essentially unchanged.

## Presence

| model | val macro-F1 | test macro-F1 | test segment IoU | predicted flicker | ground-truth flicker |
| --- | --- | --- | --- | --- | --- |
| linear frame head | 0.982 | 0.352 | 0.194 | 0.053 | 0.004 |
| GRU, window 16 | 0.986 | 0.515 | 0.239 | 0.019 | 0.004 |

Macro-F1 averages over the tools that occur in the clip. It does not show tools reported when they are never there: on the test clip the GRU reports cadiere forceps on 579 of 871 frames, the frame head on 179. A 4-frame GRU was worse than the frame head on validation during training, so it was not selected. The 16-frame GRU leads the frame head by only 0.004 on validation. On the test clip the margin is larger, and predicted flicker falls from 0.053 to 0.019. Ground-truth flicker on that clip is 0.004, so the GRU is steadier than the frame head and still flickers more than the labels.

Using the GRU to rescale or drop detector boxes does not help localization of the selected detector:

- ungated test mAP@0.5: 0.241
- score multiplied by temporal probability: 0.226
- drop if temporal probability < 0.5: 0.191

## Uncertainty and the arm

No threshold met the rule on the validation clip. At 0.60 there were 7.3% errors on 55 frames, with an upper end of 33%. From 0.65 up there were no errors, on fewer than 30 frames, and an upper end of about 31% or more.

The target set before the run was at most 10% wrong tools while acting on at least 20% of the test clip. A gate that always holds acts on 0%, so **that target was missed**. It could not have been met by another threshold either: on the test clip, none of the thresholds tried acts on 20% of frames with less than 19% wrong.

| threshold | validation: acts on | tool not in frame | test: acts on | tool not in frame | 95% interval |
| --- | --- | --- | --- | --- | --- |
| 0.20 | 98% | 3.4% | 81% | 19.6% | 8.1 to 38.2% |
| 0.35 (demo) | 68% | 1.1% | 47% | 21.5% | 6.2 to 40.6% |
| 0.50 | 27% | 0% | 23% | 19.8% | 4.3 to 40.6% |
| 0.60 | 11% | 0% | 11% | 5.2% | 0 to 31.2% |

At 0.35 all 88 wrong commands on the test clip name tools it does not contain: needle driver 85 times, cadiere forceps 3 times. Those are the two tools of the validation clip, where naming them is nearly always right. So validation could not reveal this error.

These counts read stored frames. `infer` decodes the video itself and gets slightly different confidences: 417 track and 454 hold at 0.35, against 410 and 461.

In simulation (`evaluation/simulation/`) the arm moved at most 0.16 rad after a hold began and was back at the stopping point within a second. With the camera cut for two seconds, the watchdog held until frames returned.

## Errors

At IoU 0.5 and score 0.05, each of the 1584 test boxes is counted once: 940 found with the right name, 318 found with the wrong name, 326 missed. Most wrong names (207) are on bipolar forceps. The clip applier is found with the right name 4 times in 141.

Small boxes are missed most (8 of 13 under 32 px, against 20% of the rest). Touching the image border and fast motion make little difference: 16% and 21% missed, against 21% and 21% without. `evaluation/report.md` has the tables.

`evaluate` also writes example overlays to `evaluation/failure_cases/`. They contain SurgVU frames, so that folder is not in git.

## Speed

Sequential pass over video 7 on MPS, batch 1, resolution of the file 512×640, network input 320×256. Eight warmup frames are excluded. 863 frames remain.

| stage | ms |
| --- | --- |
| preprocess | 1.4 |
| detector | 5.7 |
| temporal encoder and GRU | 13.6 |
| decode and NMS | 1.8 |
| total | 22.5 (44 frames per second) |

The 95th percentile of the total is 23.9 ms. Peak memory was 601 MB. This is one measured pass, not a repeated benchmark. An earlier pass took 67.1 ms, before NMS moved to the CPU (ADR 0002).

## Repeating the measurements

The public clips are 164 MB. On 24 December 2026 their link refused downloads (HTTP 403). With your own copy of `cat1_test_set_public.zip` in `data/raw/`, set `PYTHONPATH=src PYTORCH_ENABLE_MPS_FALLBACK=1` and run `python -m surgisense` with `download`, `preprocess`, `evaluate`, `infer --threshold 0.35`, then `dashboard --serve`. `train-detector` (`--no-augment --tag baseline`, or `--tag aug`) and `train-temporal` retrain and overwrite the checkpoints. `bash ros2/run_demo.sh 20` needs ROS 2 Jazzy with CycloneDDS, numpy and optionally mujoco in `.rosenv`.

## Limits

Seven clips. Validation and test contain different tools, and the checkpoint was chosen on validation even though it is worse on the test clip. Vessel sealer has 13 boxes, all in the test clip. The step labels in the label zip do not line up with these files, so phase recognition was not trained. The arm only switches between fixed postures in simulation.
