"""B2 - Pose: YOLOv8n-pose of project 1, unchanged, on one image at a time.

Returns a row in the project 1 pose format (person, kp0_x ... kp16_c, bx1..by2, img_w, img_h),
via src/extract_pose.pose_row, so that the streaming detector sees exactly what the model was
trained on.
"""
import threading

import cv2
import numpy as np

from .. import config  # noqa: F401  (puts src/ on sys.path)
import extract_pose  # noqa: E402

KP_COLS = extract_pose.KP_COLS
BOX_COLS = extract_pose.BOX_COLS


class PoseExtractor:
    """Loads the model once; infer() is thread-safe (one call at a time)."""

    def __init__(self, dev: str | None = None):
        self.dev = dev or extract_pose.device()
        self.model = extract_pose.load_model()
        self._lock = threading.Lock()

    def infer_image(self, img: np.ndarray) -> dict:
        with self._lock:
            row = extract_pose.pose_row(self.model, img, self.dev)
        for c in KP_COLS + BOX_COLS:
            row.setdefault(c, np.nan)
        return {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v) for k, v in row.items()}

    def infer_jpeg(self, jpeg: bytes) -> tuple[dict, np.ndarray]:
        img = decode_jpeg(jpeg)
        return self.infer_image(img), img


def decode_jpeg(jpeg: bytes) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("not a JPEG image")
    return img


def encode_jpeg(img: np.ndarray, quality: int = 80) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("JPEG encoding failed")
    return buf.tobytes()
