"""Evaluation 7.1: the visual check (B7) on every confirmed alert of URFD and GMDCSA-24, for the
three privacy variants. Resumable: rows already in p2_visual_alerts.csv are skipped.

Per alert: the 4 images of CandidateAlert.frames (t_fall - 1 s, t_fall, t_fall + 1 s, t_confirm)
are read from the video and sent once per variant. Nothing is tuned here: prompt, model and
thresholds are fixed in perception/visual.py.

Usage: python project2/eval/eval_visual.py [--datasets urfd,gmdcsa24] [--variants raw,blur,skeleton]
Outputs: project2/results/p2_visual_alerts.csv (one row per alert and variant), p2_visual.md
"""
import argparse
import sys
from pathlib import Path

import cv2
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fallagent import config  # noqa: E402
from fallagent.perception import visual  # noqa: E402
from fallagent.perception.pose import encode_jpeg  # noqa: E402

OUT = config.RESULTS / "p2_visual_alerts.csv"


def read_frames(video: str, crop: str, times: list[float]) -> list[bytes]:
    cap = cv2.VideoCapture(video)
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    dur = max(n / fps - 1 / fps, 0)
    out = []
    for t in times:
        cap.set(cv2.CAP_PROP_POS_MSEC, 1000 * min(max(t, 0), dur))
        ok, img = cap.read()
        if not ok:
            continue
        if crop == "right":
            img = img[:, img.shape[1] // 2:]
        out.append(encode_jpeg(img, 85))
    cap.release()
    return out


def summarize(df: pd.DataFrame) -> str:
    rows = []
    for (ds, v), g in df.groupby(["dataset", "variant"]):
        falls, fas = g[g.truth == "fall"], g[g.truth == "false_alert"]
        removable = fas[(fas.verdict == "not_fall") & fas.confidence.isin(["medium", "high"])]
        rows.append({"dataset": ds, "variant": v, "true falls": len(falls),
                     "falls judged not_fall (must be 0)": int((falls.verdict == "not_fall").sum()),
                     "falls judged fall": int((falls.verdict == "fall").sum()),
                     "false alerts": len(fas),
                     "false alerts judged not_fall (>= medium)": len(removable),
                     "uncertain (all)": f"{(g.verdict == 'uncertain').mean():.0%}",
                     "median latency (s)": round(g.latency_s.median(), 1)})
    t = pd.DataFrame(rows)
    return "\n".join([
        "# Visual check on replayed confirmed alerts (evaluation 7.1)", "",
        "Model gemma3:4b (Ollama), one 2x2 grid of 4 images per alert, prompt fixed before the run.",
        "URFD alerts: project 1 out-of-fold predictions; GMDCSA-24: final project 1 model. Reference:",
        "project 1 alone sends every confirmed alert to the operator.", "",
        t.to_markdown(index=False), "",
        "A false alert judged not_fall can only be closed if the person ALSO answers that they are",
        "fine (guardrail rule 1): the visual check alone never closes an alert.",
        "Per-alert answers: p2_visual_alerts.csv."])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="urfd,gmdcsa24")
    ap.add_argument("--variants", default="raw,blur,skeleton")
    args = ap.parse_args()
    alerts = pd.read_csv(config.RESULTS / "p2_alert_clips.csv")
    alerts = alerts[alerts.dataset.isin(args.datasets.split(",")) & (alerts.truth != "other")]
    done = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame(columns=["alert", "variant"])
    seen = set(zip(done.alert, done.variant))
    for i, a in enumerate(alerts.itertuples(index=False), 1):
        if not isinstance(a.video, str) or not Path(a.video).exists():
            continue
        frames = read_frames(a.video, a.crop, [a.t_fall - 1, a.t_fall, a.t_fall + 1, a.t_confirm])
        for v in args.variants.split(","):
            if (a.alert, v) in seen:
                continue
            r = visual.verify(frames, v)
            row = {"alert": a.alert, "dataset": a.dataset, "seq": a.seq, "truth": a.truth, "variant": v,
                   "verdict": r.verdict, "confidence": r.confidence, "reason": r.reason,
                   "latency_s": r.latency_s, "n_frames": len(frames)}
            pd.DataFrame([row]).to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
            print(f"[{i}/{len(alerts)}] {a.alert} {v}: {r.verdict} ({r.confidence}) {r.latency_s}s", flush=True)
    df = pd.read_csv(OUT)
    md = summarize(df)
    (config.RESULTS / "p2_visual.md").write_text(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
