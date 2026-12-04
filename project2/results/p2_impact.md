# B23 - Impact of the project 2 system (on top of the project 1 model)

Project 1 parameters: `config/impact.yaml` (central values, 1,000 people, one year), unchanged.
Project 2 parameters: `project2/config/impact_p2.yaml`. Formula: `eval/impact_p2.py`.

## Factors

| factor | value | source |
|---|---|---|
| image check clears a false alert (not_fall, medium/high) | 0/7 | measured, section 7.1, urfd, `raw` images |
| image check says not_fall on a real fall | 0/27 | measured, section 7.1 |
| agent closes when both proofs are there | 8/10 | measured in the simulator, section 7.3 |
| answers_when_false_alert | 0.8 (0.5-0.95) | hypothesis |
| ok_classified_ok | 0.9 (0.7-1.0) | hypothesis; pending section 7.2 (results/p2_classifier.md): accuracy of the class ok |
| says_ok_after_real_fall | 0.1 (0.0-0.3) | hypothesis |
| needs_help_classified_ok | 0.0 (0.0-0.05) | hypothesis; pending section 7.2: needs_help classified ok (must be 0) |

## Result

| case | s (false alerts closed) | m (real falls closed) | false alerts to the operator / year | net value / person / year (EUR) | break-even false alerts / person / day |
|---|---|---|---|---|---|
| project 1 alone | 0.0% | 0.0% | 18,250 | -108.2 | 0.021 |
| project 2, measured image check | 0.0% | 0.0% | 18,250 | -108.2 | 0.021 |
| project 2, answers_when_false_alert = 0.5 | 0.0% | 0.0% | 18,250 | -108.2 | 0.021 |
| project 2, answers_when_false_alert = 0.95 | 0.0% | 0.0% | 18,250 | -108.2 | 0.021 |
| project 2, ok_classified_ok = 0.7 | 0.0% | 0.0% | 18,250 | -108.2 | 0.021 |
| project 2, ok_classified_ok = 1.0 | 0.0% | 0.0% | 18,250 | -108.2 | 0.021 |
| WHAT IF the image check cleared 0% of false alerts | 0.0% | 0.0% | 18,250 | -108.2 | 0.021 |
| WHAT IF the image check cleared 10% of false alerts | 5.8% | 0.0% | 17,199 | -97.6 | 0.022 |
| WHAT IF the image check cleared 25% of false alerts | 14.4% | 0.0% | 15,622 | -81.7 | 0.024 |
| WHAT IF the image check cleared 50% of false alerts | 28.8% | 0.0% | 12,994 | -55.2 | 0.029 |

The break-even column is the false-alert rate of the camera (before the agent) at which the net value is zero: closing a share s of false alerts multiplies it by 1 / (1 - s).

## Reading

- **Measured today, the project 2 agent changes nothing in euros.** On the 34 confirmed URFD
  alerts, the local image check (`gemma3:4b`, real images) says `fall` on all 7 false alerts, so no
  false alert gets the first of the two proofs needed to close it: s = 0. It also never says
  `not_fall` on a real fall (0/27), so m = 0: the agent adds no missed falls either. The net value
  is therefore project 1's (central values: -108 EUR per person per year, driven by the false-alert
  rate, which is a hypothesis of project 1).
- **What would change it:** an image check that can clear false alerts. If it cleared 50 % of them,
  with the hypotheses above, 29 % of false alerts would be closed without the operator and the
  break-even false-alert rate would move from 0.021 to 0.029 per person per day. These WHAT IF rows
  are sensitivity, not results.
- **Not counted in euros:** the agent's other output for the operator, an alert that arrives
  already qualified (transcript of what the person said, image check, profile, minutes since the
  fall), and the faster call when the person asks for help (no operator call-back needed first).
  We have no measured value for operator time saved per qualified alert.
- To update when they exist: section 7.2 (classifier accuracy on `ok`, and `needs_help` classified
  `ok`), section 7.1 on GMDCSA-24, and section 7.5 on the team's videos. Re-run
  `python -m eval.impact_p2`; this reading section is kept.
