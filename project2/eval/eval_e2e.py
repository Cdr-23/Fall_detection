"""Evaluation 7.5: end to end on the team's videos, through the real pipeline and incident runner.

data/own/labels.csv (written by the team BEFORE running anything), columns:
  file      video in data/own/ (fall-01.mov, adl-01.mp4, ...)
  classes   intervals as in project 1, e.g. "Walking[0 to 4.2]; Falling[4.2 to 41.5]"
  answer    what the person says when asked (empty = no answer), e.g. "I can't get up"
Each clip is fed image by image (~15 images/s, like the phone) to the live pipeline; when an alert
is raised, the incident runs with the typed answer (the voice bricks are tested separately in 7.2).
Measured: outcome per clip, delay fall -> alert (video time), alert -> emergency call (wall time).
Usage: python project2/eval/eval_e2e.py [--speed 0]    (0 = as fast as possible)
Outputs: project2/results/p2_e2e.csv, p2_e2e.md
"""
import argparse
import asyncio
import sys
import time
from pathlib import Path

import cv2
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fallagent import bus, config, incident  # noqa: E402
from fallagent.audio import MicStream  # noqa: E402
from fallagent.live_io import LiveIO  # noqa: E402
from fallagent.perception.pose import encode_jpeg  # noqa: E402
from fallagent.pipeline import Pipeline  # noqa: E402

import external  # noqa: E402

OWN = config.ROOT / "data" / "own"
INCIDENT_TIMEOUT = 150


class SilentPhone:
    async def play(self, wav: bytes) -> bool:      # no speaker in the evaluation: skip the audio
        await asyncio.sleep(0.2)
        return True


def fall_start(classes: str):
    for name, a, _ in external.parse_classes(classes):
        if external.class_of(name) == 1:
            return a
    return None


async def run_clip(pipe: Pipeline, path: Path, answer: str, speed: float) -> dict:
    loop = asyncio.get_running_loop()
    io = LiveIO(pipe, SilentPhone(), MicStream())
    done: dict = {}
    q = bus.subscribe()

    def on_alert(alert):
        async def go():
            done["alert"] = alert
            done["alert_wall"] = time.time()
            if answer:
                io.inject_answer(answer)
            done["outcome"] = await incident.run(alert, io)
        done["task"] = asyncio.run_coroutine_threadsafe(go(), loop)

    pipe.reset()
    pipe.on_alert = on_alert
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    step, i, t_start = max(1, round(fps / 15)), 0, time.time()
    while True:
        ok, img = cap.read()
        if not ok:
            break
        i += 1
        if (i - 1) % step:
            continue
        t = (i - 1) / fps
        if img.shape[1] > 640:                       # the phone app sends 640-px-wide images
            img = cv2.resize(img, (640, round(img.shape[0] * 640 / img.shape[1])))
        await asyncio.to_thread(pipe.process, t, encode_jpeg(img, 80), img)
        if speed > 0:
            await asyncio.sleep(max(0, t / speed - (time.time() - t_start)))
    cap.release()
    if "task" in done:
        await asyncio.wait_for(asyncio.wrap_future(done["task"]), INCIDENT_TIMEOUT)
    call_wall = None
    while not q.empty():
        e = q.get_nowait()
        if (e["type"] == "call" and call_wall is None and e.get("channel") in ("message", "facetime")
                and not str(e.get("status", "")).startswith("FAILED")):
            call_wall = e["ts"]
    bus.unsubscribe(q)
    a, out = done.get("alert"), done.get("outcome")
    return {"alert": a is not None, "t_alert_video": a.t_confirm if a else None,
            "outcome": out.kind if out else "no_alert", "reason": out.reason if out else "",
            "alert_to_call_s": round(call_wall - done["alert_wall"], 1) if call_wall and a else None}


async def main_async(speed: float, labels_path: Path, out_stem: str):
    labels = pd.read_csv(labels_path, skipinitialspace=True).fillna("")
    bus.attach(asyncio.get_running_loop())
    pipe = Pipeline()
    rows = []
    for r in labels.itertuples(index=False):
        path = OWN / r.file
        if not path.exists():
            print(f"missing {path}")
            continue
        s0 = fall_start(r.classes)
        res = await run_clip(pipe, path, getattr(r, "answer", ""), speed)
        res.update(file=r.file, kind="fall" if s0 is not None else "adl", answer=getattr(r, "answer", ""),
                   fall_to_alert_s=round(res["t_alert_video"] - s0, 1) if s0 is not None and res["alert"] else None)
        if res["fall_to_alert_s"] is not None and res["alert_to_call_s"] is not None:
            res["fall_to_call_s"] = round(res["fall_to_alert_s"] + res["alert_to_call_s"], 1)
        rows.append(res)
        print(res, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(config.RESULTS / f"{out_stem}.csv", index=False)
    cols = [c for c in ["file", "kind", "answer", "outcome", "fall_to_alert_s", "alert_to_call_s", "fall_to_call_s", "reason"] if c in df]
    md = ["# End to end on the team's videos (evaluation 7.5)", "",
          "Real pipeline and incident runner; the answer of the person is typed (labels.csv), the voice",
          "bricks are evaluated separately (7.2).", "", df[cols].to_markdown(index=False)]
    (config.RESULTS / f"{out_stem}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--speed", type=float, default=0.0)
    ap.add_argument("--labels", default=str(OWN / "labels.csv"))
    ap.add_argument("--out", default="p2_e2e", help="output file stem in project2/results/")
    a = ap.parse_args()
    asyncio.run(main_async(a.speed, Path(a.labels), a.out))
