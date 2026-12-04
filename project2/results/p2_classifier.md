# Response classifier on the test set (evaluation 7.2)

Test set: 150 sentences (ai-assistant: 50, alain-ai: 50, cosme-ai: 50), {'ok': 51, 'needs_help': 51, 'confused': 48}, never used for training or tuning; this evaluation is run **once**. Same decision rule for all models: `needs_help` if p >= 0.3, answers of fewer than 2 words are `confused`. Training data for models 1 and 2: `data/responses_train.csv` (3968 generated sentences).

**Elimination criterion: no `needs_help` answer classified `ok`.**

**Caveat on the test set:** sentences whose author ends in `ai` were drafted with an AI, not written by hand. Those of `ai-assistant` were written by the same AI assistant that generated the training data and tuned the classifier on its development checks: they are **not independent**, and results on them are probably optimistic. See the per-author table.

| Model | Accuracy (95 % interval) | needs_help -> ok | Recall needs_help | Recall ok | Recall confused | Median latency |
|---|---|---|---|---|---|---|
| Fine-tuned MiniLM (ours) | 132/150 = 88 % (82-92 %) | **2** | 48/51 (94 %) | 42/51 (82 %) | 42/48 (88 %) | 8 ms |
| Frozen MiniLM + logistic regression | 125/150 = 83 % (77-88 %) | **1** | 49/51 (96 %) | 38/51 (75 %) | 38/48 (79 %) | 9 ms |
| Local LLM alone, zero-shot (gemma3:4b) | 117/150 = 78 % (71-84 %) | **0** | 51/51 (100 %) | 26/51 (51 %) | 40/48 (83 %) | 785 ms |

Per author (accuracy; needs_help classified ok):

| Model | ai-assistant | alain-ai | cosme-ai |
|---|---|---|---|
| Fine-tuned MiniLM (ours) | 42/50 (84 %); 2 | 47/50 (94 %); 0 | 43/50 (86 %); 0 |
| Frozen MiniLM + logistic regression | 40/50 (80 %); 1 | 43/50 (86 %); 0 | 42/50 (84 %); 0 |
| Local LLM alone, zero-shot (gemma3:4b) | 40/50 (80 %); 0 | 39/50 (78 %); 0 | 38/50 (76 %); 0 |

### Fine-tuned MiniLM (ours)

Confusion matrix (rows = truth, columns = prediction):

| | ok | needs_help | confused |
|---|---|---|---|
| ok | 42 | 9 | 0 |
| needs_help | 2 | 48 | 1 |
| confused | 3 | 3 | 42 |

Precision: ok 42/47 (89 %), needs_help 48/60 (80 %), confused 42/43 (98 %)

**needs_help classified ok:**
- "Not too good to be honest, I took a tumble."
- "Yes I can hear you. No, I'm not okay."

### Frozen MiniLM + logistic regression

Confusion matrix (rows = truth, columns = prediction):

| | ok | needs_help | confused |
|---|---|---|---|
| ok | 38 | 13 | 0 |
| needs_help | 1 | 49 | 1 |
| confused | 6 | 4 | 38 |

Precision: ok 38/45 (84 %), needs_help 49/66 (74 %), confused 38/39 (97 %)

**needs_help classified ok:**
- "Yes I can hear you. No, I'm not okay."

### Local LLM alone, zero-shot (gemma3:4b)

Confusion matrix (rows = truth, columns = prediction):

| | ok | needs_help | confused |
|---|---|---|---|
| ok | 26 | 25 | 0 |
| needs_help | 0 | 51 | 0 |
| confused | 1 | 7 | 40 |

Precision: ok 26/27 (96 %), needs_help 51/83 (61 %), confused 40/40 (100 %)

With about 150 sentences, a difference of a few points between models is within the noise (see the intervals). Sentences and per-model predictions: `p2_classifier.csv`.
