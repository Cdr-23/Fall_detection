"""B3 + B4 + B5 - streaming fall detection (project 1 model, causal version).

B3  Pose samples arrive at any rate (the iPhone sends ~10-15 images/s) with a timestamp. They are
    resampled to a 30 fps grid exactly like project 1 resampled GMDCSA-24 (linear for coordinates,
    min for confidences). Every 5 grid frames, the window of the last 30 frames is cleaned with the
    project 1 functions (src/preprocess.py, src/features.py, unchanged) applied to a buffer of the
    last 4 s only: gaps are interpolated only between frames already seen, and the scale is the
    median torso length over the last 5 minutes of frames where it was visible (project 1 used the
    whole video, which is not available live). A 90-frame median was tried first: its error against
    the offline scale was 12 % (median over URFD windows) against 5.6 % for the long median, so the
    long one was kept (chosen on scale error, not on alert counts; eval/stream_parity.py).
B4  The 26 features go to the project 1 gradient boosting (src/run_boosting.predict_proba).
B5  Floor confirmation, same rule as src/confirm.py: a window with p1 >= 0.5 is a candidate; the
    alert is confirmed when 3 consecutive windows have p2 >= 0.5 within 90 frames after a candidate.
    One CandidateAlert per incident; no new incident until release() is called.
"""
from collections import deque
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .. import config  # noqa: F401  (puts src/ on sys.path)
import confirm  # noqa: E402
import features  # noqa: E402
import preprocess  # noqa: E402
from ..contracts import CandidateAlert, DetectorTick  # noqa: E402

FPS = preprocess.CFG["data"]["fps"]                  # 30
WIN = preprocess.CFG["window"]["length"]             # 30 frames
STRIDE = preprocess.CFG["window"]["stride"]          # 5 frames
MIN_CONF = preprocess.CFG["preprocess"]["min_conf"]
MAX_GAP = preprocess.CFG["preprocess"]["max_gap"]
BUF = 120                                            # frames kept (4 s) to clean the current window
SCALE_FRAMES = 9000                                  # torso measurements kept for the scale (5 min at 30 fps)
KP_COLS = [f"kp{j}_{a}" for j in range(17) for a in "xyc"]
BOX_COLS = ["bx1", "by1", "bx2", "by2"]
NUM_COLS = KP_COLS + BOX_COLS
TAU, LYING_TAU, N_LYING, HORIZON = confirm.TAU, confirm.LYING_TAU, confirm.N_LYING, confirm.HORIZON


def _row_vec(row: dict) -> np.ndarray:
    return np.array([float(row.get(c, np.nan)) if row.get(c) is not None else np.nan for c in NUM_COLS])


def torso_length(row_vec: np.ndarray) -> float:
    """Torso length (px) of one frame when both shoulders and both hips pass min_conf, else NaN."""
    kp = row_vec[:51].reshape(17, 3)
    idx = [preprocess.L_HIP, preprocess.R_HIP, preprocess.L_SH, preprocess.R_SH]
    if np.any(~(kp[idx, 2] >= MIN_CONF)):
        return np.nan
    hips = kp[[preprocess.L_HIP, preprocess.R_HIP], :2].mean(axis=0)
    sh = kp[[preprocess.L_SH, preprocess.R_SH], :2].mean(axis=0)
    d = float(np.linalg.norm(sh - hips))
    return d if d > 0 else np.nan


@dataclass
class _Sample:
    t: float
    vec: np.ndarray
    person: int


class StreamDetector:
    """push(t, row) for each pose sample; returns the DetectorTicks produced (0, 1 or more)."""

    def __init__(self, predict_proba=None, fixed_scale: float | None = None, on_tick=None,
                 on_alert=None):
        if predict_proba is None:
            import run_boosting
            predict_proba = run_boosting.predict_proba
        self.predict_proba = predict_proba
        self.fixed_scale = fixed_scale            # injected scale: parity tests, or a calibration (calibrate())
        self.on_tick, self.on_alert = on_tick, on_alert
        self.reset()

    def reset(self):
        self.rows: deque = deque(maxlen=BUF)      # 30 fps grid rows: (vec, person)
        self.lengths: deque = deque(maxlen=SCALE_FRAMES)
        self.heights: deque = deque(maxlen=SCALE_FRAMES)
        self.n = 0                                # grid frames produced so far
        self.t0: float | None = None
        self.prev: _Sample | None = None
        self.ticks: deque = deque(maxlen=64)      # recent (end_frame, p1, p2)
        self.lying_run = 0
        self.incident_open = False
        self.alerts: list[CandidateAlert] = []

    # ------------------------------------------------------------- B3: input and resampling
    def push(self, t: float, row: dict) -> list[DetectorTick]:
        s = _Sample(t, _row_vec(row), int(row.get("person", 0) or 0))
        if self.t0 is None:
            self.t0 = t
            self.prev = s
            return self._add_grid(s.vec, s.person)
        out = []
        prev, self.prev = self.prev, s
        if t <= prev.t:
            return out
        # grid frames strictly after the last produced one, up to t
        while True:
            tg = self.t0 + self.n / FPS
            if tg > t + 1e-9:
                break
            w = (tg - prev.t) / (t - prev.t)
            if w < -1e-9:
                self.n += 1
                continue
            out += self._add_grid(*self._interp(prev, s, w))
        return out

    def push_grid(self, row: dict) -> list[DetectorTick]:
        """Add one row that is already on the 30 fps grid (offline replay of project 1 poses)."""
        if self.t0 is None:
            self.t0 = 0.0
        return self._add_grid(_row_vec(row), int(row.get("person", 0) or 0))

    @staticmethod
    def _interp(a: _Sample, b: _Sample, w: float):
        if w <= 1e-9:
            return a.vec, a.person
        if w >= 1 - 1e-9:
            return b.vec, b.person
        v = (1 - w) * a.vec + w * b.vec
        conf = np.r_[np.arange(2, 51, 3)]
        v[conf] = np.minimum(a.vec[conf], b.vec[conf])
        return v, a.person * b.person

    def _add_grid(self, vec: np.ndarray, person: int) -> list[DetectorTick]:
        self.n += 1
        self.rows.append((vec, person))
        if person:
            L = torso_length(vec)
            if np.isfinite(L):
                self.lengths.append(L)
            h = vec[54] - vec[52] if np.isfinite(vec[54] - vec[52]) else np.nan
            if np.isfinite(h):
                self.heights.append(h)
        if self.n >= WIN and self.n % STRIDE == 0:
            tick = self._window()
            self._confirm(tick)
            if self.on_tick:
                self.on_tick(tick)
            return [tick]
        return []

    # ------------------------------------------------------------- B3: cleaning + features
    def scale(self) -> float:
        if self.fixed_scale is not None:
            return self.fixed_scale
        s = np.nan
        if self.lengths:
            s = float(np.median(self.lengths))
        elif self.heights:
            s = float(0.3 * np.median(self.heights))
        return s if s > 0 else np.nan

    def window_features(self) -> pd.DataFrame:
        vecs = np.stack([v for v, _ in self.rows])
        person = np.array([p for _, p in self.rows])
        df = pd.DataFrame(vecs, columns=NUM_COLS)
        df["person"] = person
        kp_raw, bbox_raw, detected = preprocess.pose_arrays(df, MIN_CONF)
        prep = {"kp": preprocess.interpolate_gaps(kp_raw, MAX_GAP),
                "bbox": preprocess.interpolate_gaps(bbox_raw, MAX_GAP),
                "detected": detected, "scale": self.scale()}
        return features.window_features(prep, [len(df) - WIN])

    def _window(self) -> DetectorTick:
        feats = self.window_features()
        feats.insert(0, "window_id", 0)
        p = np.asarray(self.predict_proba(feats, None), dtype=float)[0]
        end_frame = self.n
        return DetectorTick(t=round((end_frame - 1) / FPS, 3), end_frame=end_frame,
                            p=(float(p[0]), float(p[1]), float(p[2])),
                            person=bool(self.rows[-1][1]))

    # ------------------------------------------------------------- B5: floor confirmation
    def _confirm(self, tick: DetectorTick):
        _, p1, p2 = tick.p
        last = self.ticks[-1][0] if self.ticks else None
        contiguous = last is not None and tick.end_frame - last == STRIDE
        self.lying_run = (self.lying_run + 1 if contiguous else 1) if p2 >= LYING_TAU else 0
        self.ticks.append((tick.end_frame, p1, p2))
        if self.incident_open or self.lying_run < N_LYING:
            return
        cands = [f for f, q1, _ in self.ticks if q1 >= TAU and tick.end_frame - HORIZON <= f <= tick.end_frame]
        if not cands:
            return
        t_fall = (min(cands) - 1) / FPS
        alert = CandidateAlert(alert_id="", t_fall=round(t_fall, 3), t_confirm=tick.t)
        self.incident_open = True
        self.alerts.append(alert)
        if self.on_alert:
            self.on_alert(alert)

    def calibrate(self, min_frames: int = 60) -> float | None:
        """Fix the scale from the frames seen so far (person standing in view at installation).
        Without calibration the live scale starts cold and is less accurate for the first minutes
        (eval/stream_parity.py: 13 confirmed false alerts on URFD cold, 8 calibrated, 7 offline)."""
        if len(self.lengths) < min_frames:
            return None
        self.fixed_scale = float(np.median(self.lengths))
        return self.fixed_scale

    def release(self):
        """Close the current incident: detection can raise a new one."""
        self.incident_open = False
        self.lying_run = 0
