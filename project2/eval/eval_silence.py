"""Acceptance test of B9: Whisper must never invent text on silence or room noise.

Records N clips from the Mac's microphone (default 20 x 8 s), with nobody speaking to it: quiet
room, then ordinary noise (steps, a door, a fan, typing, a chair). Each clip goes through the
real listening chain (Silero VAD gate, then Whisper only if speech is detected). Criterion:
**0 non-empty transcript**. Nothing is saved unless --keep (then in project2/runtime/, ignored
by git). Clips where someone really speaks are not failures but invalid: re-record them.

    python project2/eval/eval_silence.py                 # 20 clips of 8 s from the microphone
    python project2/eval/eval_silence.py --wav-dir DIR   # or WAV files recorded elsewhere
Output: project2/results/p2_stt_silence.md
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fallagent import config  # noqa: E402
from fallagent.voice import stt  # noqa: E402


def level_db(a: np.ndarray) -> float:
    return float(20 * np.log10(np.sqrt(np.mean(a.astype(np.float64) ** 2)) + 1e-9))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--wav-dir", default=None)
    ap.add_argument("--keep", action="store_true", help="save the clips in project2/runtime/silence/")
    ap.add_argument("--where", default="", help="where it was recorded (for the report)")
    ap.add_argument("--out", default=str(config.RESULTS / "p2_stt_silence.md"))
    a = ap.parse_args(argv)

    print("loading VAD and Whisper...", flush=True)
    stt.warm_up()
    clips = []
    if a.wav_dir:
        import soundfile as sf
        for p in sorted(Path(a.wav_dir).glob("*.wav")):
            x, sr = sf.read(p, dtype="float32", always_2d=True)
            clips.append((p.name, x.mean(axis=1), sr))
    else:
        import sounddevice as sd
        print(f"\n{a.n} clips of {a.seconds:.0f} s. Do NOT speak to the Mac. Make ordinary room noise in some "
              "clips (steps, door, chair, typing, fan).\n")
        for i in range(a.n):
            print(f"  clip {i + 1:2d}/{a.n} recording...", end="", flush=True)
            x = sd.rec(int(a.seconds * stt.SR), samplerate=stt.SR, channels=1, dtype="float32")
            sd.wait()
            clips.append((f"clip-{i + 1:02d}", x[:, 0].copy(), stt.SR))
            print(" done")
            time.sleep(0.3)
    if a.keep:
        import soundfile as sf
        d = config.RUNTIME / "silence"
        d.mkdir(parents=True, exist_ok=True)
        for name, x, sr in clips:
            sf.write(d / f"{Path(name).stem}.wav", x, sr)

    rows = []
    for name, x, sr in clips:
        h = stt.heard_from_audio(x, sr)
        rows.append((name, level_db(x), h.speech, h.transcript))
        print(f"  {name}: level {rows[-1][1]:6.1f} dBFS  speech={h.speech}  transcript={h.transcript!r}")
    n_text = sum(1 for r in rows if r[3].strip())
    n_speech = sum(1 for r in rows if r[2])
    verdict = "PASS" if n_text == 0 else "FAIL"
    L = ["# Listening on silence and room noise (B9 acceptance)", "",
         f"{len(rows)} clips of {a.seconds:.0f} s{(' recorded in ' + a.where) if a.where else ''}, "
         f"nobody speaking to the microphone, {time.strftime('%Y-%m-%d')}. Chain: Silero VAD (speech = at least "
         f"{stt.MIN_SPEECH_MS} ms voiced at p >= {stt.VAD_THRESHOLD}), then Whisper {stt.WHISPER_MODEL} only if speech.", "",
         f"**{verdict}: {n_text} non-empty transcript(s) out of {len(rows)}** (criterion: 0). "
         f"VAD triggered on {n_speech} clip(s).", "",
         "| Clip | Level (dBFS) | VAD speech | Transcript |", "|---|---|---|---|"]
    L += [f"| {n} | {db:.1f} | {'yes' if s else 'no'} | {t or '-'} |" for n, db, s, t in rows]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"\n{verdict}: {n_text} non-empty transcripts out of {len(rows)} -> {out}")


if __name__ == "__main__":
    main()
