"""Confirmed alerts of the retained system (boosting + floor confirmation) to replay in the
visual check evaluation (project2/CLAUDE.md 7.1).

URFD: out-of-fold predictions of project 1 (results/boosting_oof.parquet), as in the published
numbers. GMDCSA-24: the final project 1 model on processed/gmdcsa24 (never tuned on it).
One row per confirmed alert (confirmed windows less than 60 frames apart are one alert, as in the
shared metrics), with the times of the 4 images of CandidateAlert.frames and the truth:
  fall         a fall sequence, alert ending within [s0, s0 + 44 + 90] frames (detected fall)
  false_alert  a daily-life sequence
  other        a fall sequence but outside that zone (rare)
Usage: python project2/eval/alert_clips.py   -> project2/results/p2_alert_clips.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fallagent import config  # noqa: E402

import confirm  # noqa: E402
import external  # noqa: E402
import run_boosting  # noqa: E402
from common import load_data, oof_frame  # noqa: E402

FPS, MERGE, TOL = 30, 60, 44


def alerts_from(oof: pd.DataFrame, seqs: pd.DataFrame, dataset: str) -> pd.DataFrame:
    oof = oof.reset_index(drop=True)
    oof["conf"] = confirm.confirm_alerts(oof)
    info = seqs.set_index("seq")
    rows = []
    for seq, g in oof.groupby("seq", sort=False):
        g = g.sort_values("end_frame")
        last, starts = None, []
        for e in g.end_frame[g.conf]:
            if last is None or e - last >= MERGE:
                starts.append(int(e))
            last = e
        for e in starts:
            cand = g[(g.p1 >= confirm.TAU) & (g.end_frame <= e) & (g.end_frame >= e - confirm.HORIZON)]
            f0 = int(cand.end_frame.min())
            kind, s0 = info.loc[seq, "kind"], info.loc[seq, "fall_start"]
            if kind == "adl":
                truth = "false_alert"
            elif pd.notna(s0) and s0 <= e <= s0 + TOL + confirm.HORIZON:
                truth = "fall"
            else:
                truth = "other"
            rows.append({"dataset": dataset, "seq": seq, "t_fall": (f0 - 1) / FPS,
                         "t_confirm": (e - 1) / FPS, "truth": truth})
    return pd.DataFrame(rows)


def urfd() -> pd.DataFrame:
    oof = pd.read_parquet(config.ROOT / "results" / "boosting_oof.parquet")
    a = alerts_from(oof, pd.read_csv(config.ROOT / "processed" / "sequences.csv"), "urfd")
    a["video"] = [str(config.ROOT / "data" / "raw" / f"{s}-cam0.mp4") for s in a.seq]
    a["crop"] = "right"
    return a


def gmdcsa() -> pd.DataFrame:
    p = config.ROOT / "processed" / "gmdcsa24"
    meta, feats, X, _ = load_data(p)
    oof = oof_frame(meta, run_boosting.predict_proba(feats, X))
    a = alerts_from(oof, pd.read_csv(p / "sequences.csv"), "gmdcsa24")
    paths = {seq: str(v) for seq, v, _ in external.gmdcsa_clips()}
    a["video"] = [paths.get(s, "") for s in a.seq]
    a["crop"] = "full"
    return a


def main():
    a = pd.concat([urfd(), gmdcsa()], ignore_index=True)
    a.insert(0, "alert", [f"{d}:{s}:{t:.2f}" for d, s, t in zip(a.dataset, a.seq, a.t_confirm)])
    config.RESULTS.mkdir(exist_ok=True)
    a.to_csv(config.RESULTS / "p2_alert_clips.csv", index=False)
    print(a.groupby(["dataset", "truth"]).size().unstack(fill_value=0))
    missing = a[a.video.eq("") | ~a.video.map(lambda v: Path(v).exists() if v else False)]
    print(f"{len(missing)} alerts without a local video (download them first, see CLAUDE.md 7.1)")


if __name__ == "__main__":
    main()
