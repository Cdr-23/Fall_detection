"""B7 - Visual verification with the local multimodal model (Ollama), only during an alert.

verify(frames, variant) -> VisualVerdict. The 4 images are: 1 s before the suspected fall, the fall,
1 s after, and the confirmation (CandidateAlert.frames). The answer is forced to a JSON schema; any
error, invalid answer or timeout gives 'uncertain' (never 'not_fall').
Three privacy variants:
  raw       the real images
  blur      the whole image blurred (Gaussian, radius 12 px at 448 px wide)
  skeleton  only the YOLO skeleton drawn in white on black: no real image leaves the pose model
The 4 images are sent as ONE 2x2 grid (each image costs ~8 s of encoding on the M1 with Gemma 3 4B:
4 separate images took ~35 s, one grid ~10-15 s). Qwen2.5-VL 3B does not load in this Ollama
version (unknown architecture), so Gemma 3 4B is the model (project2/results/p2_model_choice.md).
The prompt is fixed here once, before any evaluation, and never tuned on the test alerts.
"""
import json
import time

import cv2
import numpy as np
from PIL import Image, ImageFilter

from .. import config
from ..contracts import VisualVerdict
from .pose import decode_jpeg, encode_jpeg

WIDTH = 448
TIMEOUT_S = 30.0
BLUR_RADIUS = 12
VARIANTS = ("raw", "blur", "skeleton")

PROMPT = """You are checking a home safety camera after an automatic fall alarm for an older person living alone.
{layout}
Decide what happened to the person:
- "fall": the person fell, or is now lying or sitting on the floor in a way that does not look intentional.
- "not_fall": the person is clearly fine: standing, walking, sitting on a chair, bending to pick something up, or lying down on purpose on a bed or a sofa.
- "uncertain": you cannot tell, the person is not visible, or the images are unclear.
Missing a real fall is much worse than a false alarm: when in doubt, answer "uncertain".
Give a short reason (at most 20 words) describing what you see.{extra}"""
GRID_LAYOUT = ("The image is a 2x2 grid of 4 camera frames in time order: top-left = 1 second before the suspected "
               "fall, top-right = the moment of the suspected fall, bottom-left = 1 second after, bottom-right = now.")
SKELETON_NOTE = "\nThe images show only a stick-figure skeleton of the person (white lines on black), not the real scene; the floor and furniture are not visible."

SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["fall", "not_fall", "uncertain"]},
        "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
        "reason": {"type": "string"},
    },
    "required": ["verdict", "confidence", "reason"],
}

SKELETON_EDGES = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13),
                  (13, 15), (12, 14), (14, 16), (0, 5), (0, 6), (0, 1), (0, 2), (1, 3), (2, 4)]

_client = None


def client():
    global _client
    if _client is None:
        import ollama
        _client = ollama.Client(host=config.OLLAMA_HOST, timeout=TIMEOUT_S)
    return _client


def _resize(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    return cv2.resize(img, (WIDTH, int(round(h * WIDTH / w))), interpolation=cv2.INTER_AREA)


def render_skeleton(row: dict, shape: tuple[int, int], min_conf: float = 0.3) -> np.ndarray:
    """White skeleton on black, from one pose row (project 1 format), at the image's size."""
    h, w = shape
    out = np.zeros((h, w, 3), np.uint8)
    if not row or not row.get("person"):
        return out
    pts = [(row.get(f"kp{j}_x"), row.get(f"kp{j}_y"), row.get(f"kp{j}_c") or 0) for j in range(17)]
    th = max(2, w // 160)
    for a, b in SKELETON_EDGES:
        if pts[a][2] >= min_conf and pts[b][2] >= min_conf:
            cv2.line(out, (int(pts[a][0]), int(pts[a][1])), (int(pts[b][0]), int(pts[b][1])), (255, 255, 255), th)
    for x, y, c in pts:
        if c >= min_conf:
            cv2.circle(out, (int(x), int(y)), th + 1, (255, 255, 255), -1)
    return out


def prepare_images(frames: list[bytes], variant: str, pose_rows: list[dict] | None = None) -> list[bytes]:
    """The JPEGs actually sent to the model for a privacy variant."""
    if variant not in VARIANTS:
        raise ValueError(variant)
    out = []
    for i, f in enumerate(frames):
        img = decode_jpeg(f)
        if variant == "skeleton":
            if pose_rows is None:
                from .pose import PoseExtractor
                row = _pose().infer_image(img)
            else:
                row = pose_rows[i]
            img = render_skeleton(row, img.shape[:2])
        img = _resize(img)
        if variant == "blur":
            pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).filter(ImageFilter.GaussianBlur(BLUR_RADIUS))
            img = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
        out.append(encode_jpeg(img, 85))
    return out


_pose_model = None


def _pose():
    global _pose_model
    if _pose_model is None:
        from .pose import PoseExtractor
        _pose_model = PoseExtractor()
    return _pose_model


def grid(images: list[bytes]) -> bytes:
    """2x2 montage (top-left, top-right, bottom-left, bottom-right) with a small number on each tile."""
    tiles = [decode_jpeg(b) for b in images[:4]]
    while len(tiles) < 4:
        tiles.append(np.zeros_like(tiles[-1]))
    h = min(t.shape[0] for t in tiles)
    tiles = [cv2.resize(t, (WIDTH, h)) for t in tiles]
    for i, t in enumerate(tiles):
        cv2.rectangle(t, (0, 0), (34, 30), (0, 0, 0), -1)
        cv2.putText(t, str(i + 1), (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    top, bottom = np.hstack(tiles[:2]), np.hstack(tiles[2:])
    sep = np.full((top.shape[0], 4, 3), 255, np.uint8)
    top, bottom = np.hstack([tiles[0], sep, tiles[1]]), np.hstack([tiles[2], sep, tiles[3]])
    return encode_jpeg(np.vstack([top, np.full((4, top.shape[1], 3), 255, np.uint8), bottom]), 85)


def _uncertain(reason: str, variant: str, t0: float) -> VisualVerdict:
    return VisualVerdict("uncertain", "low", reason[:120], variant, round(time.time() - t0, 2))


def verify(frames: list[bytes], variant: str | None = None, model: str | None = None,
           pose_rows: list[dict] | None = None) -> VisualVerdict:
    variant = variant or config.VISUAL_VARIANT
    t0 = time.time()
    if not frames:
        return _uncertain("no image available", variant, t0)
    try:
        images = [grid(prepare_images(frames, variant, pose_rows))]
        prompt = PROMPT.format(layout=GRID_LAYOUT, extra=SKELETON_NOTE if variant == "skeleton" else "")
        r = client().chat(model=model or config.LLM_MODEL, format=SCHEMA, keep_alive="30m",
                          options={"temperature": 0, "seed": 42, "num_ctx": 4096},
                          messages=[{"role": "user", "content": prompt, "images": images}])
        d = json.loads(r["message"]["content"])
        verdict, conf = d.get("verdict"), d.get("confidence")
        if verdict not in ("fall", "not_fall", "uncertain") or conf not in ("low", "medium", "high"):
            return _uncertain("invalid answer from the model", variant, t0)
        reason = " ".join(str(d.get("reason", "")).split()[:20])
        return VisualVerdict(verdict, conf, reason, variant, round(time.time() - t0, 2))
    except Exception as e:  # timeout, model not loaded, bad JSON: never block, never dismiss
        return _uncertain(f"visual check failed: {type(e).__name__}", variant, t0)
