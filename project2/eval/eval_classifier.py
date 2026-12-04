"""Evaluation 7.2: the response classifier (B10) on the hand-written test set, once.

Test set: project2/data/responses_test.csv (text,label,author), written for the test before any
evaluation run; never used for training or tuning. The report says who wrote the sentences and
gives the results per author: sentences drafted with an AI (authors ending in "ai" or
"ai-assistant") are flagged, those of the assistant that built the classifier are not independent.

Three classifiers, all with the same decision rule (classifier.decide: needs_help if
p >= 0.30, answers of fewer than 2 words are "confused"):
  1. fine-tuned  - all-MiniLM-L6-v2 fully fine-tuned (models/response_cls, B10);
  2. emb+logreg  - the same MiniLM, frozen (mean-pooled embeddings) + logistic regression,
                   trained on the same data/responses_train.csv;
  3. llm         - the local LLM alone, zero-shot (Ollama, JSON schema), class definitions of
                   data/responses_guidelines.md in the prompt; its answer counts as p = 1.
Measures: accuracy (95 % Wilson interval), recall and precision per class, confusion matrix,
needs_help classified ok (must be 0), median latency per sentence.

    python project2/eval/eval_classifier.py            # refuses to overwrite an earlier result
Outputs: project2/results/p2_classifier.csv (one row per sentence) and p2_classifier.md
"""
import argparse
import csv
import json
import math
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fallagent import config  # noqa: E402
from fallagent.voice import classifier  # noqa: E402
from fallagent.voice.classifier import LABELS, decide  # noqa: E402

BASE = "sentence-transformers/all-MiniLM-L6-v2"
SEED = 42
LLM_SYSTEM = (
    "An automatic home safety system has just asked an older person, after a possible fall, something like "
    "\"Did you fall? Can you hear me?\". You get the transcript of the person's answer. Classify it:\n"
    "- ok: the person is clearly fine (no fall or no harm) and needs no help, with no problem mentioned.\n"
    "- needs_help: any sign of a problem: pain, injury, cannot get up, dizziness, bleeding, breathing trouble, "
    "says they fell, asks for help or for someone, or 'fine' mixed with a problem.\n"
    "- confused: neither: does not understand, disoriented, off-topic, a question back, too short or cut off to know.\n"
    "If in doubt between ok and needs_help, answer needs_help. Reply in JSON.")
LLM_SCHEMA = {"type": "object", "properties": {"label": {"type": "string", "enum": list(LABELS)}},
              "required": ["label"]}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ------------------------------------------------------------------ the three classifiers
def run_finetuned(texts):
    classifier.load()
    classifier.predict_proba(["warm up"])
    probs, lat = [], []
    for t in texts:
        t0 = time.perf_counter()
        probs.append(classifier.predict_proba([t])[0])
        lat.append(time.perf_counter() - t0)
    return np.array(probs), lat


def _embedder():
    import torch
    from transformers import AutoModel, AutoTokenizer
    tok, model = AutoTokenizer.from_pretrained(BASE), AutoModel.from_pretrained(BASE).eval()

    def embed(texts):
        with torch.no_grad():
            enc = tok(list(texts), padding=True, truncation=True, max_length=64, return_tensors="pt")
            h = model(**enc).last_hidden_state
            m = enc["attention_mask"].unsqueeze(-1).float()
            e = (h * m).sum(1) / m.sum(1)
            return torch.nn.functional.normalize(e, dim=-1).numpy()
    return embed


def run_logreg(texts, train_rows):
    from sklearn.linear_model import LogisticRegression
    embed = _embedder()
    X = np.concatenate([embed([r["text"] for r in train_rows[i:i + 256]]) for i in range(0, len(train_rows), 256)])
    y = [LABELS.index(r["label"]) for r in train_rows]
    clf = LogisticRegression(max_iter=2000, random_state=SEED).fit(X, y)
    probs, lat = [], []
    for t in texts:
        t0 = time.perf_counter()
        probs.append(clf.predict_proba(embed([t]))[0])
        lat.append(time.perf_counter() - t0)
    return np.array(probs), lat


def run_llm(texts, model):
    import ollama
    client = ollama.Client(host=config.OLLAMA_HOST)
    probs, lat, failed = [], [], 0
    for t in texts:
        t0 = time.perf_counter()
        try:
            r = client.chat(model=model, format=LLM_SCHEMA, options={"temperature": 0, "seed": SEED},
                            messages=[{"role": "system", "content": LLM_SYSTEM},
                                      {"role": "user", "content": f"Answer: \"{t}\""}])
            lab = json.loads(r["message"]["content"])["label"]
        except Exception:
            lab, failed = "confused", failed + 1          # an unusable answer never counts as "ok"
        lat.append(time.perf_counter() - t0)
        probs.append([1.0 if lab == c else 0.0 for c in LABELS])
    return np.array(probs), lat, failed


# ------------------------------------------------------------------ metrics and report
def metrics(true, pred):
    n = len(true)
    cm = {t: {q: sum(1 for a, b in zip(true, pred) if a == t and b == q) for q in LABELS} for t in LABELS}
    k = sum(a == b for a, b in zip(true, pred))
    rec = {c: (cm[c][c], sum(cm[c].values())) for c in LABELS}
    prec = {c: (cm[c][c], sum(cm[t][c] for t in LABELS)) for c in LABELS}
    return {"n": n, "correct": k, "acc": k / n, "acc_ci": wilson(k, n), "cm": cm, "recall": rec,
            "precision": prec, "needs_help_as_ok": cm["needs_help"]["ok"]}


def fmt_frac(kn):
    k, n = kn
    return f"{k}/{n} ({100 * k / n:.0f} %)" if n else "-"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--test", default=str(config.DATA / "responses_test.csv"))
    ap.add_argument("--train", default=str(config.DATA / "responses_train.csv"))
    ap.add_argument("--llm", default="gemma3:4b")
    ap.add_argument("--models", default="finetuned,logreg,llm")
    ap.add_argument("--out", default=str(config.RESULTS / "p2_classifier"), help="output prefix (.csv, .md)")
    ap.add_argument("--force", action="store_true", help="overwrite an earlier result (the test set is used once)")
    a = ap.parse_args(argv)

    out_md, out_csv = Path(a.out + ".md"), Path(a.out + ".csv")
    if out_md.exists() and not a.force:
        sys.exit(f"{out_md} exists: the test set has already been used. Use --force only to re-run the "
                 "same evaluation (e.g. after a crash), never after changing the classifier.")
    if not Path(a.test).exists():
        sys.exit(f"{a.test} does not exist yet: write it first (data/responses_guidelines.md)")
    test = [r for r in read_csv(Path(a.test)) if r.get("text", "").strip()]
    bad = [r for r in test if r["label"] not in LABELS]
    if bad:
        sys.exit(f"unknown label in the test set: {bad[0]}")
    train = read_csv(Path(a.train))
    texts, true = [r["text"] for r in test], [r["label"] for r in test]

    runs = {}
    for m in a.models.split(","):
        print(f"running {m}...", flush=True)
        if m == "finetuned":
            p, lat = run_finetuned(texts)
            runs[m] = (p, lat, 0)
        elif m == "logreg":
            p, lat = run_logreg(texts, train)
            runs[m] = (p, lat, 0)
        elif m == "llm":
            runs[m] = run_llm(texts, a.llm)
        else:
            sys.exit(f"unknown model {m}")

    preds = {m: [decide(dict(zip(LABELS, map(float, pr))), t) for pr, t in zip(p, texts)]
             for m, (p, _, _) in runs.items()}
    res = {m: metrics(true, preds[m]) for m in runs}

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["text", "label", "author"] + [f"pred_{m}" for m in runs] +
                   [f"p_{m}_{c}" for m in runs for c in LABELS])
        for i, r in enumerate(test):
            w.writerow([r["text"], r["label"], r.get("author", "")] + [preds[m][i] for m in runs] +
                       [round(float(runs[m][0][i][j]), 4) for m in runs for j in range(len(LABELS))])

    names = {"finetuned": "Fine-tuned MiniLM (ours)", "logreg": "Frozen MiniLM + logistic regression",
             "llm": f"Local LLM alone, zero-shot ({a.llm})"}
    authors = sorted({r.get("author", "") for r in test})
    counts = {c: true.count(c) for c in LABELS}
    by_author = {au: sum(1 for r in test if r.get("author", "") == au) for au in authors}
    L = ["# Response classifier on the test set (evaluation 7.2)", "",
         f"Test set: {len(test)} sentences ({', '.join(f'{au or 'unknown'}: {n}' for au, n in by_author.items())}), "
         f"{counts}, never used for training or tuning; this evaluation is run **once**. Same decision rule for "
         f"all models: `needs_help` if p >= {classifier.NEEDS_HELP_THRESHOLD}, answers of fewer than 2 words are "
         "`confused`. Training data for models 1 and 2: `data/responses_train.csv` "
         f"({len(train)} generated sentences).", "",
         "**Elimination criterion: no `needs_help` answer classified `ok`.**", ""]
    if any(au.endswith("ai") or au == "ai-assistant" for au in authors):
        L += ["**Caveat on the test set:** sentences whose author ends in `ai` were drafted with an AI, not written "
              "by hand. Those of `ai-assistant` were written by the same AI assistant that generated the training "
              "data and tuned the classifier on its development checks: they are **not independent**, and results "
              "on them are probably optimistic. See the per-author table.", ""]
    L += [
         "| Model | Accuracy (95 % interval) | needs_help -> ok | Recall needs_help | Recall ok | Recall confused | Median latency |",
         "|---|---|---|---|---|---|---|"]
    for m, r in res.items():
        lo, hi = r["acc_ci"]
        L.append(f"| {names[m]} | {r['correct']}/{r['n']} = {100 * r['acc']:.0f} % ({100 * lo:.0f}-{100 * hi:.0f} %) | "
                 f"**{r['needs_help_as_ok']}** | {fmt_frac(r['recall']['needs_help'])} | {fmt_frac(r['recall']['ok'])} | "
                 f"{fmt_frac(r['recall']['confused'])} | {1000 * statistics.median(runs[m][1]):.0f} ms |")
    L += ["", "Per author (accuracy; needs_help classified ok):", "",
          "| Model | " + " | ".join(au or "unknown" for au in authors) + " |", "|---|" + "---|" * len(authors)]
    for m in runs:
        cells = []
        for au in authors:
            idx = [i for i, r in enumerate(test) if r.get("author", "") == au]
            k = sum(preds[m][i] == true[i] for i in idx)
            nh = sum(1 for i in idx if true[i] == "needs_help" and preds[m][i] == "ok")
            cells.append(f"{k}/{len(idx)} ({100 * k / len(idx):.0f} %); {nh}")
        L.append(f"| {names[m]} | " + " | ".join(cells) + " |")
    for m, r in res.items():
        L += ["", f"### {names[m]}", "", "Confusion matrix (rows = truth, columns = prediction):", "",
              "| | " + " | ".join(LABELS) + " |", "|---|" + "---|" * len(LABELS)]
        L += [f"| {t} | " + " | ".join(str(r["cm"][t][q]) for q in LABELS) + " |" for t in LABELS]
        L += ["", "Precision: " + ", ".join(f"{c} {fmt_frac(r['precision'][c])}" for c in LABELS)]
        if runs[m][2]:
            L.append(f"{runs[m][2]} LLM answers were unusable and counted as `confused`.")
        miss = [(t, p) for t, p, x in zip(true, preds[m], texts) if t == "needs_help" and p == "ok"]
        if miss:
            L += ["", "**needs_help classified ok:**"] + [f"- \"{x}\"" for t, p, x in zip(true, preds[m], texts)
                                                          if t == "needs_help" and p == "ok"]
    L += ["", "With about 150 sentences, a difference of a few points between models is within the noise "
          "(see the intervals). Sentences and per-model predictions: `p2_classifier.csv`."]
    out_md.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {out_md} and {out_csv}")
    for m, r in res.items():
        print(f"  {m:10s} acc {r['acc']:.3f}  needs_help->ok {r['needs_help_as_ok']}")


if __name__ == "__main__":
    main()
