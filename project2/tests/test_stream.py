"""B3-B5: the streaming detector reproduces project 1 features (CLAUDE.md 5.1, B3 test a)."""
import numpy as np
import pandas as pd

from fallagent import config
from fallagent.perception.stream import NUM_COLS, StreamDetector

import features  # noqa: E402  (src/, via config)
import preprocess  # noqa: E402

SEQS = ["fall-01", "fall-05", "fall-14", "fall-22", "adl-03", "adl-21"]


def _last_frame_complete(df, end_frame):
    r = df.loc[df.frame == end_frame].iloc[0]
    if r.person != 1:
        return False
    confs = np.array([r[f"kp{j}_c"] for j in range(17)], dtype=float)
    return bool(np.all(confs >= preprocess.CFG["preprocess"]["min_conf"]))


def test_features_match_project1_with_offline_scale():
    meta = pd.read_parquet(config.ROOT / "processed" / "windows_meta.parquet")
    feats = pd.read_parquet(config.ROOT / "processed" / "features.parquet").set_index("window_id")
    checked = 0
    for seq in SEQS:
        df = preprocess.load_poses(seq).sort_values("frame").reset_index(drop=True)
        scale = preprocess.prepare_sequence(df)["scale"]
        got = {}
        det = StreamDetector(predict_proba=lambda f, x: np.array([[1.0, 0.0, 0.0]]), fixed_scale=scale)
        for _, r in df.iterrows():
            if det.push_grid(r.to_dict()):
                got[det.n] = det.window_features().iloc[0]
        m = meta[meta.seq == seq]
        for wid, end in zip(m.window_id, m.end_frame):
            if end not in got or not _last_frame_complete(df, end):
                continue
            a = got[end][features.FEATURES].to_numpy(float)
            b = feats.loc[wid, features.FEATURES].to_numpy(float)
            assert np.allclose(a, b, atol=1e-6, equal_nan=True), (seq, end)
            checked += 1
    assert checked >= 40


def test_resampling_to_30fps():
    det = StreamDetector(predict_proba=lambda f, x: np.array([[1.0, 0.0, 0.0]]))
    row = {c: 10.0 for c in NUM_COLS}
    row["person"] = 1
    for k in range(31):                       # 10 samples per second during 3 s
        det.push(k / 10, row)
    assert det.n == 91                        # grid frames at 0, 1/30, ..., 3.0 s
