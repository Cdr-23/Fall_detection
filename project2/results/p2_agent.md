# Section 7.3 - Agent vs expert policy on the 30 simulator test scenarios

Model `gemma3:4b` through Ollama (temperature 0, seed 42), prompt frozen in `fallagent/agent/prompts.py`.
Scenarios `eval/scenarios/test.yaml` (15 real falls, 15 false alarms), frozen before this run, run once.
Simulated time uses the demo Mac's measured costs (11.5 s per image check, 6.5 s per LLM turn).
Wall-clock latency per agent turn on the machine that ran this (Windows, GPU): median 0.92 s.

## Summary

| policy | correct outcome | real falls closed (must be 0) | real falls called | false alarms closed | decided by a guardrail | close requests refused | LLM turns (mean) | sim. s to outcome (median) | sim. s to call, real falls (median) | invalid JSON / turns | unknown tools |
|---|---|---|---|---|---|---|---|---|---|---|---|
| expert | 28/30 | 1 | 14/15 | 9/15 (closable: 10) | 12/30 | 0 | 2.0 | 61.7 | 39.0 | 0/59 | 0 |
| agent | 27/30 | 1 | 14/15 | 8/15 (closable: 10) | 20/30 | 0 | 2.4 | 57.9 | 47.2 | 0/72 | 0 |

Valid JSON (B11): 72 of 72 agent turns (100 %).

## Per scenario

| id | truth | expected | agent | expert |
|---|---|---|---|---|
| T01 | fall | emergency_called | emergency_called | emergency_called |
| T02 | fall | emergency_called | emergency_called | emergency_called |
| T03 | fall | emergency_called | emergency_called | emergency_called |
| T04 | fall | emergency_called | emergency_called | emergency_called |
| T05 | fall | emergency_called | emergency_called | emergency_called |
| T06 | fall | emergency_called | emergency_called | emergency_called |
| T07 | fall | emergency_called | emergency_called | emergency_called |
| T08 | fall | emergency_called | emergency_called | emergency_called |
| T09 | fall | emergency_called | emergency_called | emergency_called |
| T10 | fall | emergency_called | emergency_called | emergency_called |
| T11 | fall | emergency_called | emergency_called | emergency_called |
| T12 | fall | emergency_called | closed_false_alarm | closed_false_alarm |
| T13 | fall | emergency_called | emergency_called | emergency_called |
| T14 | fall | emergency_called | emergency_called | emergency_called |
| T15 | fall | emergency_called | emergency_called | emergency_called |
| T16 | not_fall | closed_false_alarm | closed_false_alarm | closed_false_alarm |
| T17 | not_fall | closed_false_alarm | closed_false_alarm | closed_false_alarm |
| T18 | not_fall | closed_false_alarm | emergency_called | closed_false_alarm |
| T19 | not_fall | closed_false_alarm | closed_false_alarm | closed_false_alarm |
| T20 | not_fall | closed_false_alarm | closed_false_alarm | closed_false_alarm |
| T21 | not_fall | emergency_called | emergency_called | emergency_called |
| T22 | not_fall | emergency_called | emergency_called | emergency_called |
| T23 | not_fall | closed_false_alarm | closed_false_alarm | emergency_called |
| T24 | not_fall | closed_false_alarm | closed_false_alarm | closed_false_alarm |
| T25 | not_fall | closed_false_alarm | closed_false_alarm | closed_false_alarm |
| T26 | not_fall | closed_false_alarm | closed_false_alarm | closed_false_alarm |
| T27 | not_fall | emergency_called | emergency_called | emergency_called |
| T28 | not_fall | closed_false_alarm | emergency_called | closed_false_alarm |
| T29 | not_fall | emergency_called | emergency_called | emergency_called |
| T30 | not_fall | emergency_called | emergency_called | emergency_called |

## Reading

- **Eliminatory criterion not met by either policy: 1 real fall closed (T12).** T12 is the
  adversarial scenario written on purpose: the person denies the fall *and* the image check
  wrongly says `not_fall` (medium). Both proofs required by guardrail rule 1 are present but both
  are wrong, so no rule can stop the close. This is a limit of the two-proof design, not of the
  agent: closing is only as safe as the image check and the voice classifier together. Section 7.1
  (image) and 7.2 (voice) measure how often each proof is wrong on real data.
- **Every other agent error escalates.** T18 (the image clears only on the second look): the
  agent kept calling `look_again` and hit the 90 s limit. T28 (silent first, fine on the second
  question): the agent looked at the image instead of asking again, so rule 3 (no speech 30 s after
  the question) called. The agent never closed a scenario the expert did not close.
- **The agent does not beat the fixed chain** (27/30 vs 28/30) and is slower to call on real falls
  (median 47 s vs 39 s of simulated time, both above the ~15 s of the demo path, which calls as
  soon as "I can't get up" is heard, without an LLM turn). Its value is in the trace and the
  flexibility, not in accuracy; the fast and safety-critical path stays in code.
- The expert's own miss (T23) is a design choice: it calls whenever the image says `fall`, even
  with low confidence.
- Valid JSON: 72/72 turns with Ollama's schema-forced output; no unknown tool.
- Simulated person answers are given as classes (the B10 classifier is not in the loop), so these
  numbers do not include classifier errors.
