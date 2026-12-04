# Streaming detector vs project 1 (URFD, 70 sequences)

Out-of-fold for both rows: each sequence is predicted by a boosting refitted without its fold,
with project 1's hyper-parameters for that fold (no new tuning). The offline row reproduces
project 1's published numbers; the streaming row is what the live system would have done.

| pipeline                             | falls_raw   |   false_alerts_raw | falls_confirmed   |   false_alerts_confirmed |   mean_abs_p1_diff_vs_offline |
|:-------------------------------------|:------------|-------------------:|:------------------|-------------------------:|------------------------------:|
| offline (project 1)                  | 29/30       |                 15 | 27/30             |                        7 |                    0          |
| streaming, cold start (causal scale) | 29/30       |                 27 | 26/30             |                       13 |                    0.0312184  |
| streaming, calibrated scale          | 29/30       |                 16 | 26/30             |                        8 |                    0.00262325 |

Reading. With a calibrated scale the live pipeline matches project 1 (same falls within one,
one more false alert): causal gap filling costs almost nothing. The cold-start row is
pessimistic: URFD clips last 5-10 s, so the torso scale is estimated from a few seconds just
before the fall; at home the system runs for hours. Product consequence: a 5-second standing
calibration at installation, and in the demo the presenter stands before falling.

With the offline scale injected, the 26 features are identical to processed/features.parquet
on every window whose last frame has all keypoints (tests/test_stream.py); the remaining
differences come from the causal torso scale (last 90 frames instead of the whole video) and
from gaps that project 1 filled with future frames.

Causal scale at the end of each sequence / offline scale: mean 1.000, min 1.000, max 1.000.
