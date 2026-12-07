# Reliability features on real data: UCF101 split 1 (2026-11-13)

First real-data numbers for the per-prediction error estimate (A4, `expected_error`) and the "not sure" rule (R2). No
model was retrained; both use the stored test predictions of finished runs.

## Error estimate (A4): frozen r3d_18, campaign03 job 1

Fitted during training (`error_model.json`), scored on the 3,783 official test clips
(`eval_output_*/error_calibration.json` of `<data>\results\ucf101-campaign03\r3d18_frozen\split1\seed42\deeptune-20261104-exp1`).

| Measure | Value |
|---|---|
| Stated mean error vs observed | 14.0 % vs 16.4 % (it understates) |
| Calibration error (10 bins) | 0.038; largest bin gap 0.078 |
| Bins whose observed error is inside the 95 % interval | 2 of 10 |
| AUROC for telling wrong predictions from right ones | 0.89 |
| Brier score of the error estimate | 0.095 |

It ranks risky predictions well, but its numbers understate the test error. The validation clips it was fitted on are
also new actors (grouped split), so "new actors" alone does not explain it. More likely: the same 959 validation clips
chose the epoch (`validation_used_for_model_selection: true`, best epoch 27) and fitted the error model, and the test
actors (g01-g07) differ from the train/validation actors (g08-g25). Read `expected_error` as a ranking, not as a
calibrated probability, on this data.

## "Not sure" rule (R2): calibrate on test actors g01-g03, check on g04-g07

UCF101 uses every group for train, validation or test, so no unseen groups remain for a calibration split. The models
never saw the test list, so `abstention_on_test_actors.py` splits it by actor: 1,591 clips (303 class x actor groups)
calibrate, 2,192 clips (404 groups) check. No person, scene or camera is on both sides. Learn then Test, selective risk,
delta 0.05, uncalibrated max probability, as in `deeptune.py`. Output: `<data>\results\ucf101-abstention-actors02`
(`actors01` is the first run, before the group-weighted column and the partition study; same fixed-partition rules).

The rule bounds a group-weighted error (draw a group with an answered clip, then one of its answered clips), so that
is the column that checks it. The clip-pooled error is shown too.

| Model (error answering all, check actors) | Target | Answers (check) | Group-weighted error among answers (check) | Clip-pooled error (95 % interval) |
|---|---|---|---|---|
| r3d_18 (16.5 %) | 5 % | 27.5 % | 0.55 % | 0.17 % (clip 0.00-0.92 %, group bootstrap 0.0-0.55 %) |
| r3d_18 (16.5 %) | 10 % | 49.5 % | 3.9 % | 1.1 % (clip 0.57-1.9 %, group bootstrap 0.49-1.9 %) |
| V-JEPA 2 + SigLIP ensemble (6.8 %) | 5 % | 74.1 % | 0.91 % | 0.99 % (clip 0.56-1.6 %, group bootstrap 0.0-2.4 %) |
| V-JEPA 2 + SigLIP ensemble (6.8 %) | 2 % | 0 % (refused) | - | 303 groups support targets down to about 4.1 % |

**Every partition of the actors** (added for review V-069; same script, `abstention_partitions*.csv`): all 35 ways to
pick 3 of the 7 test actors for calibration, the other 4 checking. A fit that cannot certify the target answers nothing
("refused").

| Model | Target | Fitted / refused | Fits whose check error (group-weighted) exceeded the target | Worst check error | Answers (check), range |
|---|---|---|---|---|---|
| r3d_18 | 5 % | 18 / 17 | 0 | 1.5 % | 27.5-34.5 % |
| r3d_18 | 10 % | 35 / 0 | 0 | 5.0 % | 44.1-59.2 % |
| V-JEPA 2 + SigLIP ensemble | 5 % | 30 / 5 | 0 | 2.6 % | 32.5-80.7 % |
| V-JEPA 2 + SigLIP ensemble | 2 % | 0 / 35 | - | - | - |

The 35 partitions overlap (each actor is in many of them), so "0 misses" is not a failure-rate estimate; it shows the
result does not hinge on the g01-g03 choice.

What this shows:
- On the check actors the group-weighted error stayed under the target for all 3 fitted rules of the fixed partition
  and for every fitted rule of all 35 partitions, with a wide margin: the rule is conservative with about 300
  calibration groups (each fit warns that it rests on few answered units). How much it answers depends a lot on which
  actors calibrate (ensemble at 5 %: 32-81 %).
- A better model answers far more at the same target: 74 % against 28 % at 5 %.
- A 2 % target needs more calibration groups than UCF101's test actors provide; the rule says so instead of guessing.

Caveats: one split; the headline partition (actors g01-g03) was fixed, not chosen after looking. Groups of one actor can be
correlated across classes, which the group-level guarantee does not model. The ensemble's weight and the r3d_18 run's
weights were chosen on validation, never on these test clips.
