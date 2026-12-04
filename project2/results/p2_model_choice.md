# Model choice on the demo Mac (Apple M1, 8 GB, Ollama 0.40.21) — 4 Dec 2026

| Candidate | Loads? | Memory loaded | Visual check (one 2x2 grid of 4 frames) | Text turn (short JSON) |
|---|---|---|---|---|
| qwen2.5vl:3b | **No**: Ollama 0.40 fails with `unknown model architecture: 'qwen25vl'` | — | — | — |
| **gemma3:4b** (retained) | Yes | 2.8 GB (GPU) | ~11.5 s (4 separate images: ~35 s, ~8 s of encoding per image) | ~6.5 s, ~17 tokens/s |

Consequences (measured, not tuned):
- `LLM_MODEL=gemma3:4b` for both the visual check (B7) and the agent (B11): one model loaded once.
- The 4 alert images go to the model as **one 2x2 grid** (`perception/visual.py`), timeout 30 s.
- An agent turn costs ~6 s: the safety-critical fast path (needs_help heard ⇒ call) must not wait
  for an LLM turn; the guardrails trigger the call directly (CLAUDE.md section 6, rules 2-7).
- With Gemma loaded, macOS reported 16 % of memory free: Whisper and Kokoro must stay small.
- To do (Aristote, B11): share of valid JSON over 20 simulator turns.
