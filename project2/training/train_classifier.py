"""B10 - Fine-tune the response classifier (project2/CLAUDE.md section 5.2).

sentence-transformers/all-MiniLM-L6-v2, fully fine-tuned as a 3-class sequence classifier
(ok / needs_help / confused): 4 epochs, lr 3e-5, batch 32, seed 42. Training data:
data/responses_train.csv (gen_responses.py); validation: 10 % of it, stratified. The test set
(data/responses_test.csv) is never read here except to check that no test sentence leaked in.

Weights -> project2/models/response_cls/ (ignored by git, reproducible with this script).
Validation report -> project2/results/p2_classifier_train.md.

    python project2/training/train_classifier.py
"""
import argparse
import csv
import json
import random
import re
import sys
import time
from pathlib import Path

import numpy as np

P2 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P2))
from fallagent.config import DATA, MODELS, RESULTS  # noqa: E402
from fallagent.voice.classifier import LABELS, NEEDS_HELP_THRESHOLD, decide  # noqa: E402

BASE = "sentence-transformers/all-MiniLM-L6-v2"
SEED = 42


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9' ]", " ", s.lower())).strip()


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def stratified_split(rows, frac, rng):
    train, val = [], []
    for lab in LABELS:
        r = [x for x in rows if x["label"] == lab]
        rng.shuffle(r)
        k = int(round(len(r) * frac))
        val += r[:k]
        train += r[k:]
    rng.shuffle(train)
    return train, val


def evaluate(model, tok, rows, device, batch=128):
    import torch
    model.eval()
    probs = []
    with torch.no_grad():
        for i in range(0, len(rows), batch):
            enc = tok([r["text"] for r in rows[i:i + batch]], padding=True, truncation=True,
                      max_length=64, return_tensors="pt").to(device)
            probs.append(torch.softmax(model(**enc).logits, -1).cpu().numpy())
    p = np.concatenate(probs)
    pred = [decide(dict(zip(LABELS, map(float, x))), r["text"]) for x, r in zip(p, rows)]
    true = [r["label"] for r in rows]
    cm = {t: {q: sum(1 for a, b in zip(true, pred) if a == t and b == q) for q in LABELS} for t in LABELS}
    acc = float(np.mean([a == b for a, b in zip(true, pred)]))
    recall = {t: cm[t][t] / max(1, sum(cm[t].values())) for t in LABELS}
    return {"accuracy": acc, "recall": recall, "confusion": cm, "needs_help_as_ok": cm["needs_help"]["ok"]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default=str(DATA / "responses_train.csv"))
    ap.add_argument("--out", default=str(MODELS / "response_cls"))
    ap.add_argument("--report", default=str(RESULTS / "p2_classifier_train.md"))
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--limit", type=int, default=None, help="use only N sentences (smoke test)")
    a = ap.parse_args(argv)

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    rng = random.Random(SEED)

    rows = [r for r in read_csv(Path(a.data)) if r["label"] in LABELS and r["text"].strip()]
    test_path = DATA / "responses_test.csv"
    if test_path.exists():
        test = {norm(r["text"]) for r in read_csv(test_path)}
        leaked = [r["text"] for r in rows if norm(r["text"]) in test]
        if leaked:
            sys.exit(f"{len(leaked)} test sentences are in the training data (e.g. {leaked[0]!r}): regenerate it")
    else:
        print("WARNING: data/responses_test.csv does not exist yet; section 8 asks to write it before training")
    if a.limit:
        rng.shuffle(rows)
        rows = rows[: a.limit]
    train, val = stratified_split(rows, 0.10, rng)
    print(f"{len(train)} train / {len(val)} validation sentences")

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)),
        label2id={l: i for i, l in enumerate(LABELS)}).to(device)
    lab_id = {l: i for i, l in enumerate(LABELS)}
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    steps = a.epochs * ((len(train) + a.batch - 1) // a.batch)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)

    history, t0 = [], time.time()
    for ep in range(a.epochs):
        model.train()
        order = list(range(len(train)))
        rng.shuffle(order)
        losses = []
        for i in range(0, len(order), a.batch):
            b = [train[j] for j in order[i:i + a.batch]]
            enc = tok([r["text"] for r in b], padding=True, truncation=True, max_length=64,
                      return_tensors="pt").to(device)
            y = torch.tensor([lab_id[r["label"]] for r in b], device=device)
            loss = model(**enc, labels=y).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            losses.append(loss.item())
        m = evaluate(model, tok, val, device)
        history.append({"epoch": ep + 1, "train_loss": float(np.mean(losses)), **m})
        print(f"epoch {ep + 1}: loss {np.mean(losses):.3f}, val acc {m['accuracy']:.3f}, "
              f"recall {json.dumps({k: round(v, 3) for k, v in m['recall'].items()})}, "
              f"needs_help->ok {m['needs_help_as_ok']} ({time.time() - t0:.0f} s)")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model.to("cpu").save_pretrained(out)
    tok.save_pretrained(out)
    print(f"saved to {out}")

    last = history[-1]
    counts = {l: sum(1 for r in rows if r["label"] == l) for l in LABELS}
    cm = last["confusion"]
    lines = [
        "# Response classifier: training and validation (B10)",
        "",
        f"Base model `{BASE}`, fully fine-tuned: {a.epochs} epochs, lr {a.lr}, batch {a.batch}, seed {SEED}, "
        f"device {device}, {time.time() - t0:.0f} s.",
        f"Data `{Path(a.data).name}`: {len(rows)} sentences {counts}; validation = 10 % of it, stratified "
        f"({len(val)} sentences). Decision rule: `needs_help` if p >= {NEEDS_HELP_THRESHOLD}, else the most probable class.",
        "",
        "These are **validation** numbers on generated sentences: they check the training, not the real-world "
        "performance. The test numbers (hand-written sentences) are in `p2_classifier.md`.",
        "",
        "| Epoch | Train loss | Val accuracy | Recall ok | Recall needs_help | Recall confused | needs_help -> ok |",
        "|---|---|---|---|---|---|---|",
    ]
    for h in history:
        r = h["recall"]
        lines.append(f"| {h['epoch']} | {h['train_loss']:.3f} | {h['accuracy']:.3f} | {r['ok']:.3f} | "
                     f"{r['needs_help']:.3f} | {r['confused']:.3f} | {h['needs_help_as_ok']} |")
    lines += ["", "Validation confusion matrix, last epoch (rows = truth, columns = prediction):", "",
              "| | " + " | ".join(LABELS) + " |", "|---|" + "---|" * len(LABELS)]
    lines += [f"| {t} | " + " | ".join(str(cm[t][q]) for q in LABELS) + " |" for t in LABELS]
    Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    Path(a.report).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"report: {a.report}")


if __name__ == "__main__":
    main()
