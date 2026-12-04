# Fall alert agent — fully on-device (15.071 Project 2)

**What it does.** A phone films the room of an older person living alone. A Mac in the home runs
everything locally, with no cloud API. The project 1 fall detector watches the skeleton all the time
and keeps no image. Only when it confirms a fall does an **agent** take over: a local multimodal model
looks at a few images, the phone **asks the person** whether they are fine and listens to the answer,
and the agent decides, within fixed safety rules, to close a false alarm or to **call the telecare
emergency line** (a message, then a FaceTime audio call that reads a summary). Target user: a
telecare operator.

## How it works

```
iPhone (camera, mic, speaker) ──HTTPS/WebSocket──▶ Mac
  pose (YOLOv8n-pose) ─▶ streaming windows ─▶ gradient boosting ─▶ floor confirmation   (project 1, always on)
                                                                     │ confirmed fall
  agent (harness + gemma3:4b) ◀─ tools: look (2x2 grid of 4 frames) · speak (Kokoro) · listen
                                  (Silero VAD + Whisper base.en + fine-tuned classifier) · profile ·
                                  memory · notify · call
        │ every action goes through code guardrails
        ▼
  close (only with 2 proofs: image "not a fall" AND the person says they are fine)  or  call the line
```

**Safety rules, in code, outside the model.** The agent can always escalate, never close alone.
Silence, a confused answer, an uncertain image, a model error or a timeout all lead to the call. The
call can only reach allow-listed demo numbers (never 112 / 911 / …). Images stay in memory (8 s) and
are written only during an incident, then deleted.

## Run it (Mac, Apple Silicon)

```bash
git checkout project2
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r project2/requirements.txt
brew install ollama mkcert ffmpeg
ollama serve &
ollama pull gemma3:4b
cp project2/.env.example project2/.env        # demo numbers, model, port
cd project2 && ../.venv/bin/python -m fallagent   # prints the iPhone and console URLs
```

On the iPhone: install mkcert's root certificate once (`mkcert -CAROOT`), open the printed
`https://<mac-ip>:8443/phone` and press Start. On the Mac: open `/console`, press **Warm-up**, stand in
view and press **Calibrate**. Without a phone, **Replay** feeds a video through the same pipeline
and the person's answer can be typed. Tests: `pytest project2/tests -q`.

## Results so far (all in `project2/results/`)

| What | Result | File |
|---|---|---|
| Live pipeline vs project 1 (URFD, out-of-fold) | Same falls (26/30 vs 27/30 confirmed) and 8 vs 7 confirmed false alerts with a calibrated body scale; 13 false alerts from a cold start | `p2_stream_parity.md` |
| Pose on the live path | Identical to project 1 (0 px); 75 images/s on an M1 | `tests/test_stream.py` |
| Model choice on the M1 (8 GB) | `qwen2.5vl:3b` does not load in Ollama 0.40; `gemma3:4b`: 2.8 GB, ~11.5 s per visual check, ~6.5 s per agent turn | `p2_model_choice.md` |
| Visual check on 95 confirmed alerts (URFD 27 falls + 7 false alerts; GMDCSA-24 52 + 9) | Safe but not discriminating: on real images it says "fall" to all 95 (0 falls missed, 0 false alerts closed); blurred or skeleton-only images give mostly "uncertain" (65-97 %). In 285 answers it never said "not a fall": a person lying down is seen as fallen | `p2_visual.md` |
| Whole system, replayed URFD fall, real agent | profile and memory read, question asked, answer heard, guardrail call: ~26 s from alert to call (voice on the Mac, no phone) | console / `incident.py` |
| Memory with every model loaded (pose, Gemma, Whisper, Kokoro) | 18 % free on the 8 GB M1 | — |
| End to end on one fall filmed by the team (4K, whole body in view) | alert 1.2 s after the fall starts, emergency line called 17 s after it (Cosme's M1, call in dry-run); one clip: a demonstration, not a measure | `p2_e2e.md` |
| Classifier, agent, memory | see the team's reports | `p2_visual.md`, `p2_classifier.md`, `p2_agent.md`, `p2_memory.md`, `p2_e2e.md` |

## Limits

A 4-billion-parameter model on a laptop is slow (seconds per step) and less reliable than a large
cloud model: the design compensates with code guardrails and a fast path that does not wait for it.
The evaluation uses public datasets and our own videos, acted by young people. The emergency line
is a team member's phone; nothing here calls real emergency services.

Data: URFD (Kwolek & Kepski, 2014, CC BY-NC-SA 4.0), GMDCSA-24 (Alam et al., 2024, CC BY 4.0).
Project 1 (the fall detector) is described in the repository root `README.md`.
