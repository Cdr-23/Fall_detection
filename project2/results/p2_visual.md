# Visual check on replayed confirmed alerts (evaluation 7.1)

Model gemma3:4b (Ollama), one 2x2 grid of 4 images per alert, prompt fixed before the run.
URFD alerts: project 1 out-of-fold predictions; GMDCSA-24: final project 1 model. Reference:
project 1 alone sends every confirmed alert to the operator.

| dataset   | variant   |   true falls |   falls judged not_fall (must be 0) |   falls judged fall |   false alerts |   false alerts judged not_fall (>= medium) | uncertain (all)   |   median latency (s) |
|:----------|:----------|-------------:|------------------------------------:|--------------------:|---------------:|-------------------------------------------:|:------------------|---------------------:|
| gmdcsa24  | blur      |           52 |                                   0 |                   1 |              9 |                                          0 | 97%               |                 11.4 |
| gmdcsa24  | raw       |           52 |                                   0 |                  52 |              9 |                                          0 | 0%                |                 11   |
| gmdcsa24  | skeleton  |           52 |                                   0 |                   8 |              9 |                                          0 | 87%               |                 12.1 |
| urfd      | blur      |           27 |                                   0 |                   2 |              7 |                                          0 | 88%               |                 11.3 |
| urfd      | raw       |           27 |                                   0 |                  27 |              7 |                                          0 | 0%                |                 11.1 |
| urfd      | skeleton  |           27 |                                   0 |                  12 |              7 |                                          0 | 65%               |                 12.3 |

A false alert judged not_fall can only be closed if the person ALSO answers that they are
fine (guardrail rule 1): the visual check alone never closes an alert.
Per-alert answers: p2_visual_alerts.csv.
