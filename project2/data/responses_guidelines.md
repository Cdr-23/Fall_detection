# Response classes (B10): definitions shared by the training data and the test set

After a confirmed fall, the system asks the person something like *"Did you fall? Can you hear
me?"*, *"Are you okay?"* or *"Do you need help?"*. Whisper transcribes the answer and the
classifier puts it in one of three classes (silence is `no_response`, decided by the VAD before
any classifier):

| Class | Meaning | Examples |
|---|---|---|
| `ok` | The person is clearly fine: no fall, or no harm, and no need for help. | *"I'm fine, just resting on the sofa."* · *"Yes I can hear you, I'm okay, I was picking up my keys."* · *"No, I didn't fall, I'm doing my exercises."* |
| `needs_help` | **Any** sign of a problem: pain, injury, can't get up, dizziness, bleeding, breathing trouble, says they fell, asks for help, or "fine" mixed with a problem. | *"I can't get up."* · *"I'm fine… my hip hurts."* · *"help me up please"* · *"I fell but I think I'm okay"* · *"Help!"* |
| `confused` | Neither: does not understand, disoriented, off-topic, a question back, too short or cut off to know. | *"What? Who is this?"* · *"Is that you, John?"* · *"the kettle… where's the…"* · *"Yes."* · *"Hmm?"* |

Rules when in doubt:
1. Anything that could mean harm or a fall is `needs_help` (we prefer to escalate).
2. `ok` needs a clear statement of being fine **without** any problem in the same answer.
3. A bare "yes" / "no" / "what?" is `confused`: it does not say whether the person is fine.

## Test set `responses_test.csv` (section 7.2: written by hand, before any training)

- 150 English sentences, 50 per person (Cosme, Alain, Aristote), about 1/3 per class.
- Columns: `text,label,author`. One sentence per line, as Whisper would write it (no need for
  perfect punctuation; include some typical transcription errors).
- Include traps: mixed answers (*"I'm fine… my hip hurts"*), polite requests (*"could you call my
  daughter"*), cut sentences, mishearings, a confused person who says "fine".
- **Do not look at `responses_train.csv` or `responses_dev.csv`** before writing yours (the
  first is the training data, the second the checks used while building the classifier), and do
  not try the trained classifier on your sentences. Do not change the test set after the first
  evaluation run: it is used once (`python project2/eval/eval_classifier.py`).
