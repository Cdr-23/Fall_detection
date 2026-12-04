# Response classifier: training and validation (B10)

Base model `sentence-transformers/all-MiniLM-L6-v2`, fully fine-tuned: 4 epochs, lr 3e-05, batch 32, seed 42, device mps, 39 s.
Data `responses_train.csv`: 3968 sentences {'ok': 1383, 'needs_help': 1387, 'confused': 1198}; validation = 10 % of it, stratified (397 sentences). Decision rule: `needs_help` if p >= 0.3, else the most probable class.

These are **validation** numbers on generated sentences: they check the training, not the real-world performance. The test numbers (hand-written sentences) are in `p2_classifier.md`.

| Epoch | Train loss | Val accuracy | Recall ok | Recall needs_help | Recall confused | needs_help -> ok |
|---|---|---|---|---|---|---|
| 1 | 0.759 | 0.912 | 0.862 | 0.942 | 0.933 | 5 |
| 2 | 0.255 | 0.935 | 0.928 | 0.935 | 0.942 | 5 |
| 3 | 0.177 | 0.945 | 0.949 | 0.950 | 0.933 | 3 |
| 4 | 0.144 | 0.942 | 0.935 | 0.950 | 0.942 | 3 |

Validation confusion matrix, last epoch (rows = truth, columns = prediction):

| | ok | needs_help | confused |
|---|---|---|---|
| ok | 129 | 0 | 9 |
| needs_help | 3 | 132 | 4 |
| confused | 6 | 1 | 113 |
