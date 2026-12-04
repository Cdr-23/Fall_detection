# Response classifier: training and validation (B10)

Base model `sentence-transformers/all-MiniLM-L6-v2`, fully fine-tuned: 4 epochs, lr 3e-05, batch 32, seed 42, device mps, 42 s.
Data `responses_train.csv`: 3966 sentences {'ok': 1389, 'needs_help': 1382, 'confused': 1195}; validation = 10 % of it, stratified (397 sentences). Decision rule: `needs_help` if p >= 0.3, else the most probable class.

These are **validation** numbers on generated sentences: they check the training, not the real-world performance. The test numbers (hand-written sentences) are in `p2_classifier.md`.

| Epoch | Train loss | Val accuracy | Recall ok | Recall needs_help | Recall confused | needs_help -> ok |
|---|---|---|---|---|---|---|
| 1 | 0.776 | 0.909 | 0.856 | 0.986 | 0.883 | 1 |
| 2 | 0.254 | 0.919 | 0.935 | 0.986 | 0.825 | 1 |
| 3 | 0.176 | 0.932 | 0.899 | 0.986 | 0.908 | 1 |
| 4 | 0.135 | 0.927 | 0.878 | 0.986 | 0.917 | 1 |

Validation confusion matrix, last epoch (rows = truth, columns = prediction):

| | ok | needs_help | confused |
|---|---|---|---|
| ok | 122 | 4 | 13 |
| needs_help | 1 | 136 | 1 |
| confused | 7 | 3 | 110 |
