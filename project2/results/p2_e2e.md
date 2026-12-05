# End to end on the team's videos (evaluation 7.5)

Real pipeline and incident runner; the answer of the person is typed (labels.csv), the voice
bricks are evaluated separately (7.2).

| file        | kind   | answer         | outcome          |   fall_to_alert_s |   alert_to_call_s |   fall_to_call_s | reason                          |
|:------------|:-------|:---------------|:-----------------|------------------:|------------------:|-----------------:|:--------------------------------|
| fall-02.mov | fall   | I can't get up | emergency_called |               1.2 |              15.8 |               17 | guardrail rule5_image_fall_high |

Run on Cosme's Mac (M1, 8 GB), 4 Dec 2026: one fall filmed by Cosme (4K, landscape, whole body in
view), label written before running (fall starts at 2.3 s). The call ran in dry-run mode
(`CALL_DRY_RUN=1`: every step except sending and dialling). The response classifier is not trained
on this Mac, so the typed answer counted as `confused`; the call was triggered by guardrail rule 5
(image: fall, high confidence). On the demo Mac (classifier trained) Aristote measured 12 s from
alert to call with "I can't get up" (`needs_help`, rule 2). One clip: a demonstration, not a measure.
