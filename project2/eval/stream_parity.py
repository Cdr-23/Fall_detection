"""B3 test (b): replay the 70 URFD pose files through the streaming detector (causal scale) and
compare with project 1's offline pipeline, out-of-fold: for each of the 5 project 1 folds, the
boosting is refitted on the 4 other folds with the hyper-parameters project 1 chose for that fold
(results/boosting_params.csv, no new tuning), then predicts the held-out sequences both from the
offline features and from the streaming detector. Output: project2/results/p2_stream_parity.md, .csv.
Usage: python project2/eval/stream_parity.py
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fallagent import config  # noqa: E402
from fallagent.perception.stream import StreamDetector  # noqa: E402

import confirm  # noqa: E402
import features  # noqa: E402
import metrics  # noqa: E402
import preprocess  # noqa: E402
import run_boosting  # noqa: E402
import tree_tuning  # noqa: E402
from common import FEATURES  # noqa: E402

warnings.filterwarnings("ignore")


def main():
    meta = pd.read_parquet(config.ROOT / "processed" / "windows_meta.parquet")
    feats = pd.read_parquet(config.ROOT / "processed" / "features.parquet")
    seqs = pd.read_csv(config.ROOT / "processed" / "sequences.csv")
    params = pd.read_csv(config.ROOT / "results" / "boosting_params.csv")
    params = params[params.fold != "final"].assign(fold=lambda d: d.fold.astype(int)).set_index("fold")
    X, y = feats[FEATURES], meta["y"].to_numpy()
    p_off = np.zeros((len(meta), 3))
    fold_model = {}
    for k in sorted(meta.fold.unique()):
        tr, te = (meta.fold != k).to_numpy(), (meta.fold == k).to_numpy()
        pk = {c: (int(v) if c != "gb__learning_rate" else float(v)) for c, v in params.loc[k].items()
              if c.startswith("gb__")}
        model = tree_tuning.fit(run_boosting.make_model().set_params(**pk), X[tr], y[tr], weighted=True)
        p_off[te] = model.predict_proba(X[te])
        fold_model[k] = model
    rows, rows_cal, scales = [], [], []
    for seq in meta.seq.unique():
        df = preprocess.load_poses(seq).sort_values("frame").reset_index(drop=True)
        model = fold_model[int(meta.loc[meta.seq == seq, "fold"].iloc[0])]
        det = StreamDetector(predict_proba=lambda f, x, m=model: m.predict_proba(f[FEATURES]))
        ticks = {}
        for _, r in df.iterrows():
            for tk in det.push_grid(r.to_dict()):
                ticks[tk.end_frame] = tk.p
        off_scale = preprocess.prepare_sequence(df)["scale"]
        scales.append((seq, off_scale, det.scale()))
        cal = StreamDetector(predict_proba=lambda f, x, m=model: m.predict_proba(f[FEATURES]), fixed_scale=off_scale)
        ticks_cal = {}
        for _, r in df.iterrows():
            for tk in cal.push_grid(r.to_dict()):
                ticks_cal[tk.end_frame] = tk.p
        m = meta[meta.seq == seq]
        for wid, end in zip(m.window_id, m.end_frame):
            rows.append((wid, *ticks.get(end, (np.nan, np.nan, np.nan))))
            rows_cal.append((wid, *ticks_cal.get(end, (np.nan, np.nan, np.nan))))
    cols = ["window_id", "p0", "p1", "p2"]
    st = pd.DataFrame(rows, columns=cols).set_index("window_id").loc[meta.window_id]
    st_cal = pd.DataFrame(rows_cal, columns=cols).set_index("window_id").loc[meta.window_id]
    out = []
    for name, P in (("offline (project 1)", p_off), ("streaming, cold start (causal scale)", st.to_numpy()),
                    ("streaming, calibrated scale", st_cal.to_numpy())):
        oof = metrics_frame(meta, P)
        raw = metrics.event_metrics(oof, seqs)
        conf = confirm.confirmed_events(oof, seqs)
        out.append({"pipeline": name, "falls_raw": f"{raw['n_detected']}/{raw['n_falls']}",
                    "false_alerts_raw": raw["false_alerts_adl"],
                    "falls_confirmed": f"{conf['n_detected']}/{conf['n_falls']}",
                    "false_alerts_confirmed": conf["false_alerts_adl"],
                    "mean_abs_p1_diff_vs_offline": float(np.nanmean(np.abs(P[:, 1] - p_off[:, 1])))})
    res = pd.DataFrame(out)
    sc = pd.DataFrame(scales, columns=["seq", "offline_scale", "causal_scale_end"])
    ratio = (sc.causal_scale_end / sc.offline_scale).describe()[["mean", "min", "max"]]
    config.RESULTS.mkdir(exist_ok=True)
    res.to_csv(config.RESULTS / "p2_stream_parity.csv", index=False)
    md = ["# Streaming detector vs project 1 (URFD, 70 sequences)", "",
          "Out-of-fold for both rows: each sequence is predicted by a boosting refitted without its fold,",
          "with project 1's hyper-parameters for that fold (no new tuning). The offline row reproduces",
          "project 1's published numbers; the streaming row is what the live system would have done.", "",
          res.to_markdown(index=False), "",
          "Reading. With a calibrated scale the live pipeline matches project 1 (same falls within one,",
          "one more false alert): causal gap filling costs almost nothing. The cold-start row is",
          "pessimistic: URFD clips last 5-10 s, so the torso scale is estimated from a few seconds just",
          "before the fall; at home the system runs for hours. Product consequence: a 5-second standing",
          "calibration at installation, and in the demo the presenter stands before falling.", "",
          "With the offline scale injected, the 26 features are identical to processed/features.parquet",
          "on every window whose last frame has all keypoints (tests/test_stream.py); the remaining",
          "differences come from the causal torso scale (last 90 frames instead of the whole video) and",
          "from gaps that project 1 filled with future frames.", "",
          f"Causal scale at the end of each sequence / offline scale: mean {ratio['mean']:.3f}, "
          f"min {ratio['min']:.3f}, max {ratio['max']:.3f}."]
    (config.RESULTS / "p2_stream_parity.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def metrics_frame(meta, P):
    from common import oof_frame
    P = np.nan_to_num(np.asarray(P, float), nan=0.0)
    P[P.sum(axis=1) == 0] = [1, 0, 0]
    return oof_frame(meta, P)


if __name__ == "__main__":
    main()
