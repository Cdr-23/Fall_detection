"""B10 - Generate the training sentences of the response classifier (project2/CLAUDE.md 5.2).

Output: project2/data/responses_train.csv with columns text,label,source.
- ~3 000 sentences written by the local LLM (Ollama), with prompts varied by class, persona
  (age, situation, hearing), state and speaking style, forced to JSON by schema;
- plus hand-written templates expanded combinatorially (source = "template");
- plus transcription-noise variants of some of them (source ends with "+asr");
- deduplicated; any sentence of the hand-written test set (responses_test.csv), if it exists,
  is removed (exact match after normalisation) - the test set is never used for training.
Class definitions: project2/data/responses_guidelines.md.

    python project2/training/gen_responses.py                 # full run (~20-30 min on an M1)
    python project2/training/gen_responses.py --calls 6       # quick try
"""
import argparse
import csv
import itertools
import json
import random
import re
import sys
import time
from pathlib import Path

P2 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P2))
from fallagent.config import DATA, OLLAMA_HOST  # noqa: E402

SEED = 42
LABELS = ("ok", "needs_help", "confused")
OUT = DATA / "responses_train.csv"
TEST = DATA / "responses_test.csv"

QUESTIONS = ["Did you fall? Can you hear me?", "Are you okay?", "Do you need help?",
             "Hello, this is your telecare system. Are you hurt?", "Can you get up by yourself?",
             "I noticed you might have fallen. How are you feeling?", "Please answer me, are you all right?"]
PERSONAS = ["an 87-year-old woman who lives alone and wears a hearing aid",
            "a 79-year-old retired man, a bit grumpy, who hates fuss",
            "a 92-year-old woman, very polite and soft-spoken",
            "an 83-year-old man with a strong regional accent",
            "a 75-year-old woman, active, a little impatient",
            "a 90-year-old man who speaks slowly and hesitates a lot",
            "an 81-year-old woman with mild memory problems",
            "an 88-year-old widower who is embarrassed to ask for anything"]
STATES = {
    "ok": ["was lying on the sofa or bed on purpose to rest or nap", "bent down to pick up something they dropped",
           "is doing stretching or floor exercises", "sat down quickly on a chair or the floor on purpose",
           "is looking for something under the bed or the sofa", "is playing with the cat or the grandchildren on the floor",
           "is fine and slightly annoyed by the false alarm", "is fine and thanks the system for checking"],
    "needs_help": ["fell and cannot get up", "fell and has pain in the hip, wrist, back, knee or head",
                   "feels dizzy or faint", "is bleeding a little", "has trouble breathing",
                   "says they are fine but mentions pain or not being able to stand",
                   "asks for a family member, a neighbour or an ambulance", "has been on the floor for a long time and is cold",
                   "is scared and asks for help", "can only say a few words, weakly"],
    "confused": ["does not understand who is talking", "thinks the voice is the TV, the radio or the doorbell",
                 "answers about something unrelated (the kettle, the cat, the weather)",
                 "mishears the question and asks to repeat", "is disoriented about where or when they are",
                 "calls for a relative who is not there", "starts a sentence and does not finish it",
                 "answers with a single unclear word or sound"],
}
STYLES = ["very short (2 to 5 words)", "one normal sentence", "two sentences", "hesitant, with 'um', 'uh' and pauses written as '...'",
          "rambling and a bit off-track", "polite and formal", "irritated", "scared and breathless"]
CLASS_RULES = {
    "ok": "The person is clearly fine: no fall or no harm, no help needed. Never mention any pain, dizziness or problem.",
    "needs_help": ("The person has a problem: pain, injury, cannot get up, dizziness, bleeding, breathing trouble, "
                   "says they fell, or asks for help. Some answers may start with 'I'm fine' but then mention the problem."),
    "confused": ("The person's answer does not tell whether they are fine or need help: they do not understand, are "
                 "disoriented, off-topic, ask something back, or say something too short or cut off to know. "
                 "Do not mention pain, falling or asking for help, and do not clearly say they are fine."),
}

SCHEMA = {"type": "object", "properties": {"sentences": {"type": "array", "items": {"type": "string"}}},
          "required": ["sentences"]}

# ------------------------------------------------------------------ hand-written templates
TEMPLATES = {
    "ok": [
        "{pre}I'm {fine}, {why}.",
        "{pre}no, I didn't fall, {why}.",
        "{pre}yes I can hear you, I'm {fine}.",
        "{pre}I'm {fine}, no need to call anyone.",
        "{pre}everything's {fine}, {why}.",
        "{pre}no need to {request}, I'm {fine}.",
        "{pre}don't {request}, I'm {fine}, really.",
        "{pre}I'm on the {ground} on purpose, {why}.",
        "{pre}I'm doing my exercises on the {ground}, I'm {fine}.",
    ],
    "needs_help": [
        "{pre}I can't get up.",
        "{pre}my {part} hurts.",
        "{pre}I'm {fine} but my {part} hurts.",
        "{pre}I fell, {plea}.",
        "{pre}{plea}, I can't move my {part}.",
        "{pre}I feel {bad}.",
        "{pre}I think I broke my {part}.",
        "{pre}{ask} {request}?",
        "{pre}{request}, please.",
        "{pre}I need someone to {request}.",
        "{pre}I'm {floorpos}on the {ground}{floortail}",
    ],
    "confused": [
        "{pre}{huh}",
        "{pre}who is this?",
        "{pre}is that you, {name}?",
        "{pre}where am I?",
        "{pre}the {thing} is... where's the...",
        "{pre}sorry, what did you say?",
        "{pre}is it time for {meal} already?",
    ],
}
SLOTS = {
    "pre": ["", "oh ", "um ", "yes, ", "hello, ", "uh, ", "oh dear, "],
    "fine": ["fine", "okay", "all right", "alright", "perfectly fine"],
    "why": ["just resting", "I was having a nap", "I was picking up my glasses", "I'm doing my exercises",
            "I was looking under the bed", "I sat down on purpose", "I was just lying on the sofa"],
    "part": ["hip", "wrist", "back", "leg", "head", "knee", "arm", "shoulder", "ankle"],
    "plea": ["please help me", "help me please", "call my daughter", "call an ambulance", "I need help", "call someone"],
    "ask": ["can you", "could you", "would you", "will you"],
    "request": ["call my daughter", "call my son", "call my neighbour", "send someone over", "call the doctor",
                "call an ambulance", "get someone to help me", "assist me", "give me a hand", "help me get up",
                "fetch somebody", "phone my husband", "come and help me", "get me some help", "tell my family"],
    "floorpos": ["", "stuck ", "still ", "lying ", "down "],
    "ground": ["floor", "ground"],
    "floortail": [".", " and I can't get up.", ", please come.", " in the kitchen.", " in the bathroom.",
                  ", I slipped.", " and it hurts.", ", I've been here a while."],
    "bad": ["dizzy", "faint", "sick", "very cold", "weak", "short of breath"],
    "huh": ["what?", "hmm?", "yes.", "no.", "pardon?", "eh?", "hello?", "who's there?"],
    "name": ["John", "Mary", "Robert", "mum", "Peter", "darling"],
    "thing": ["kettle", "cat", "telly", "door", "radio", "garden"],
    "meal": ["lunch", "tea", "dinner", "breakfast"],
}


def expand_templates(rng: random.Random, per_template: int = 30) -> list[tuple[str, str, str]]:
    rows = []
    for label, temps in TEMPLATES.items():
        for t in temps:
            keys = re.findall(r"{(\w+)}", t)
            combos = list(itertools.product(*[SLOTS[k] for k in keys]))
            rng.shuffle(combos)
            n = 2 * per_template if "{request}" in t else per_template   # many request wordings
            for combo in combos[:n]:
                s = t.format(**dict(zip(keys, combo)))
                rows.append((s[0].upper() + s[1:], label, "template"))
    return rows


# ------------------------------------------------------------------ transcription noise
FILLERS = ["um", "uh", "er", "well"]


def asr_noise(s: str, rng: random.Random) -> str:
    """Whisper-like variants that keep the meaning: case, punctuation, fillers, repeats, cut endings."""
    words = s.split()
    ops = rng.sample(["lower", "nopunct", "filler", "repeat", "comma"], k=rng.randint(1, 3))
    if "filler" in ops and len(words) > 2:
        words.insert(rng.randint(0, len(words) - 1), rng.choice(FILLERS))
    if "repeat" in ops and len(words) > 1:
        i = rng.randint(0, len(words) - 1)
        words.insert(i, words[i])
    out = " ".join(words)
    if "nopunct" in ops:
        out = re.sub(r"[.,!?;:]", "", out)
    if "comma" in ops:
        out = out.replace("...", ",")
    if "lower" in ops:
        out = out.lower()
    return out


# ------------------------------------------------------------------ LLM generation
def build_prompt(label: str, rng: random.Random, n: int) -> str:
    q, persona, state, style = (rng.choice(QUESTIONS), rng.choice(PERSONAS),
                                rng.choice(STATES[label]), rng.choice(STYLES))
    return (f"An automatic home safety system has just asked an older person, by voice: \"{q}\"\n"
            f"The person is {persona}. Right now the person {state}.\n"
            f"Write {n} different things this person could say back, as spoken English transcribed by "
            f"speech recognition. Style: {style}. Vary the wording a lot; no numbering, no quotes, no "
            f"stage directions.\nConstraint: {CLASS_RULES[label]}\n"
            f"Return JSON: {{\"sentences\": [...]}}")


def clean(s: str) -> str:
    """Typography as Whisper writes it: straight quotes, '...' for ellipses, single spaces."""
    s = s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    s = s.replace("…", "...").replace('"', "")
    return re.sub(r"\s+", " ", s).strip()


def generate_llm(model: str, calls_per_class: int, n_per_call: int, rng: random.Random):
    import ollama
    client = ollama.Client(host=OLLAMA_HOST)
    rows, t0, k = [], time.time(), 0
    total = calls_per_class * len(LABELS)
    for i in range(calls_per_class):
        for label in LABELS:
            k += 1
            prompt = build_prompt(label, rng, n_per_call)
            try:
                r = client.chat(model=model, messages=[{"role": "user", "content": prompt}], format=SCHEMA,
                                options={"temperature": 1.0, "seed": SEED + k, "num_predict": 1200})
                sents = json.loads(r["message"]["content"]).get("sentences", [])
            except Exception as e:
                print(f"  call {k}: {type(e).__name__}: {e}", file=sys.stderr)
                continue
            rows += [(clean(s), label, f"llm:{model}") for s in sents if isinstance(s, str) and 1 <= len(s.split()) <= 40]
            if k % 15 == 0 or k == total:
                print(f"  {k}/{total} calls, {len(rows)} sentences, {time.time() - t0:.0f} s", flush=True)
    return rows


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9' ]", " ", s.lower())).strip()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default="gemma3:4b", help="Ollama model used to write the sentences")
    ap.add_argument("--calls", type=int, default=50, help="LLM calls per class")
    ap.add_argument("--per-call", type=int, default=20, help="sentences asked per call")
    ap.add_argument("--noise-frac", type=float, default=0.3, help="share of sentences also added with ASR noise")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--reuse-llm", default=None, metavar="CSV",
                    help="take the LLM sentences of an earlier run from this CSV instead of calling the LLM again")
    a = ap.parse_args(argv)
    rng = random.Random(SEED)

    if a.reuse_llm:
        with open(a.reuse_llm, newline="", encoding="utf-8") as f:
            llm = [(r["text"], r["label"], r["source"]) for r in csv.DictReader(f) if r["source"] == f"llm:{a.model}"]
        print(f"reusing {len(llm)} LLM sentences from {a.reuse_llm}")
    else:
        llm = generate_llm(a.model, a.calls, a.per_call, rng)
    rows = llm + expand_templates(rng)
    rows += [(asr_noise(t, rng), lab, src + "+asr") for t, lab, src in rows if rng.random() < a.noise_frac]

    test_norm = set()
    if TEST.exists():
        with open(TEST, newline="", encoding="utf-8") as f:
            test_norm = {norm(r["text"]) for r in csv.DictReader(f)}
    seen, out, dropped_test = set(), [], 0
    for t, lab, src in rows:
        n = norm(t)
        if not n or n in seen:
            continue
        if n in test_norm:
            dropped_test += 1
            continue
        # the same sentence under two labels would be noise: keep the first one only
        seen.add(n)
        out.append((t, lab, src))
    rng.shuffle(out)

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["text", "label", "source"])
        w.writerows(out)
    counts = {lab: sum(1 for _, l, _ in out if l == lab) for lab in LABELS}
    print(f"wrote {len(out)} sentences to {a.out}: {counts}; "
          f"{len(rows) - len(out) - dropped_test} duplicates and {dropped_test} test sentences removed")


if __name__ == "__main__":
    main()
