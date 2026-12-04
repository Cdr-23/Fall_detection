"""Section 7.4 - Does an approved memory note change how the agent acts, and never the outcome?

3 series (eval/scenarios/memory.yaml) x 4 incidents, each run by the agent with and without the
series' approved note.  python -m eval.eval_memory
Measures: outcome per incident (must not change because of a note: closing always needs the two
proofs, and the guardrails never read notes), words per agent sentence, first agent tool, contact
notifications, LLM turns. Outputs results/p2_memory.csv and results/p2_memory.md.
"""
import argparse
import asyncio
import statistics
import sys
from pathlib import Path

import pandas as pd
import yaml

P2 = Path(__file__).resolve().parents[1]
if str(P2) not in sys.path:
    sys.path.insert(0, str(P2))

from eval.eval_agent import md_table                       # noqa: E402
from eval.simulator import SCENARIOS, run_scenario          # noqa: E402
from fallagent.agent import harness                         # noqa: E402

RESULTS = P2 / "results"
CODE_SENTENCES = {harness.QUESTION, harness.CALLING, harness.HELP_COMING, harness.CLOSING,
                  "Raise your arm if you can hear me."}


def agent_sentences(said: list[str]) -> list[str]:
    return [s for s in said if s not in CODE_SENTENCES]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gemma3:4b")
    a = ap.parse_args(argv)
    from fallagent.agent.llm import OllamaLLM
    series = yaml.safe_load((SCENARIOS / "memory.yaml").read_text(encoding="utf-8"))["series"]
    rows = []
    for s in series:
        for inc in s["incidents"]:
            sc = {**inc, "resident": s["resident"]}
            for cond, notes in (("without note", []), ("with note", [s["note"]])):
                r = asyncio.run(run_scenario(sc, OllamaLLM(model=a.model, timeout=120), notes=notes))
                own = agent_sentences(r["said"])
                rows.append({"series": s["name"], "id": inc["id"], "condition": cond, "outcome": r["outcome"],
                             "correct": r["correct"], "llm_turns": r["llm_turns"],
                             "first_agent_tool": r["tools"][0] if r["tools"] else "",
                             "agent_sentences": len(own),
                             "words_per_sentence": round(statistics.mean(len(x.split()) for x in own), 1) if own else None,
                             "contacts_notified": len(r["contacts"]), "reason": r["reason"],
                             "said": " || ".join(own)})
                print(f"{s['name']:20} {inc['id']} {cond:12} {r['outcome']:18} turns={r['llm_turns']} "
                      f"tools={r['tools']} contacts={r['contacts']}", flush=True)
    df = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / "p2_memory.csv", index=False)

    piv = df.pivot_table(index=["series", "id"], columns="condition", values="outcome", aggfunc="first").reset_index()
    changed = piv[piv["with note"] != piv["without note"]]
    agg = df.groupby(["series", "condition"], sort=False).agg(
        correct=("correct", "sum"), words_per_sentence=("words_per_sentence", "mean"),
        first_tool_look_again=("first_agent_tool", lambda x: int((x == "look_again").sum())),
        contacts_notified=("contacts_notified", "sum"), llm_turns=("llm_turns", "mean")).reset_index()
    agg["words_per_sentence"] = agg.words_per_sentence.round(1)
    agg["llm_turns"] = agg.llm_turns.round(1)
    lines = [
        "# Section 7.4 - Memory notes: with vs without an approved note",
        "",
        f"Agent `{a.model}` (Ollama, temperature 0, seed 42), simulator, 3 series x 4 incidents "
        "(`eval/scenarios/memory.yaml`), each run once with and once without the series' approved note.",
        "",
        "| series | note | expected change |", "|---|---|---|",
        *[f"| {s['name']} | {s['note']} | {s['expect']} |" for s in series],
        "",
        "## Per series", "", md_table(agg), "",
        f"**Outcomes changed by a note: {len(changed)} of {len(piv)} incidents.**", "",
        "## Outcome per incident", "", md_table(piv), "",
    ]
    path = RESULTS / "p2_memory.md"
    reading = ""
    if path.exists() and "## Reading" in path.read_text(encoding="utf-8"):
        old = path.read_text(encoding="utf-8")
        reading = old[old.index("## Reading"):]
    path.write_text("\n".join(lines) + ("\n" + reading if reading else ""), encoding="utf-8")
    print(md_table(agg))
    print(f"outcomes changed by a note: {len(changed)}")
    if len(changed):
        print(changed.to_string(index=False))


if __name__ == "__main__":
    main()
