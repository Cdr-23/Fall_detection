"""Section 7.3 - The agent against the expert policy on the 30 test scenarios of the simulator.

Run once, after the prompt and the policies were frozen:  python -m eval.eval_agent
Outputs results/p2_agent.csv (one row per scenario and policy) and results/p2_agent.md.
Simulated time uses the demo Mac's measured costs (11.5 s per image check, 6.5 s per agent LLM
turn); the wall-clock latency per LLM turn is measured on the machine that runs this script.
"""
import argparse
import asyncio
import platform
import statistics
import sys
from pathlib import Path

import pandas as pd

P2 = Path(__file__).resolve().parents[1]
if str(P2) not in sys.path:
    sys.path.insert(0, str(P2))

from eval.simulator import ExpertPolicy, run_scenario, test_scenarios   # noqa: E402
from fallagent import config                                              # noqa: E402

RESULTS = P2 / "results"


def run_all(policy_name: str, model: str) -> list[dict]:
    rows = []
    for sc in test_scenarios():
        if policy_name == "agent":
            from fallagent.agent.llm import OllamaLLM
            pol = OllamaLLM(model=model, timeout=120)     # generous: a cold model load is not a test failure
        else:
            pol = ExpertPolicy()
        r = asyncio.run(run_scenario(sc, pol, timed=True))
        r["policy"] = policy_name
        rows.append(r)
        print(f"{policy_name:6} {r['id']} {r['outcome']:18} {'ok ' if r['correct'] else 'BAD'} turns={r['llm_turns']} "
              f"t={r['sim_seconds']}s {r['reason'][:50]}", flush=True)
    return rows


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for pol, d in df.groupby("policy", sort=False):
        falls, fa = d[d.truth == "fall"], d[d.truth == "not_fall"]
        turns = d.llm_turns.sum()
        out.append({
            "policy": pol,
            "correct outcome": f"{d.correct.sum()}/{len(d)}",
            "real falls closed (must be 0)": int(d.real_fall_closed.sum()),
            "real falls called": f"{(falls.outcome == 'emergency_called').sum()}/{len(falls)}",
            "false alarms closed": f"{(fa.outcome == 'closed_false_alarm').sum()}/{len(fa)} "
                                   f"(closable: {(fa.expected == 'closed_false_alarm').sum()})",
            "decided by a guardrail": f"{d.forced_by_guardrail.sum()}/{len(d)}",
            "close requests refused": int(d.close_refused.sum()),
            "LLM turns (mean)": round(d.llm_turns.mean(), 1),
            "sim. s to outcome (median)": round(d.sim_seconds.median(), 1),
            "sim. s to call, real falls (median)": round(falls.call_at_s.dropna().median(), 1) if falls.call_at_s.notna().any() else None,
            "invalid JSON / turns": f"{int(d.invalid_json.sum())}/{int(turns)}",
            "unknown tools": int(d.unknown_tool.sum()),
        })
    return pd.DataFrame(out)


def md_table(df: pd.DataFrame) -> str:
    """Markdown table without the optional `tabulate` dependency."""
    cols = [str(c) for c in df.columns]
    rows = [["" if pd.isna(v) else str(v) for v in r] for r in df.itertuples(index=False)]
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] +
                     ["| " + " | ".join(r) + " |" for r in rows])


def write_md(df: pd.DataFrame, summary: pd.DataFrame, model: str, path: Path) -> None:
    per = df.pivot_table(index=["id", "truth", "expected"], columns="policy", values="outcome", aggfunc="first").reset_index()
    agent = df[df.policy == "agent"]
    lat = agent.llm_wall_s[agent.llm_wall_s > 0]
    turns = int(agent.llm_turns.sum())
    valid = turns - int(agent.invalid_json.sum()) - int(agent.unknown_tool.sum())
    lines = [
        "# Section 7.3 - Agent vs expert policy on the 30 simulator test scenarios",
        "",
        f"Model `{model}` through Ollama (temperature 0, seed 42), prompt frozen in `fallagent/agent/prompts.py`.",
        "Scenarios `eval/scenarios/test.yaml` (15 real falls, 15 false alarms), frozen before this run, run once.",
        "Simulated time uses the demo Mac's measured costs (11.5 s per image check, 6.5 s per LLM turn).",
        f"Wall-clock latency per agent turn on the machine that ran this ({platform.system()}, GPU): "
        f"median {statistics.median(lat):.2f} s." if len(lat) else "",
        "",
        "## Summary",
        "",
        md_table(summary),
        "",
        f"Valid JSON (B11): {valid} of {turns} agent turns ({100 * valid / max(turns, 1):.0f} %).",
        "",
        "## Per scenario",
        "",
        md_table(per),
        "",
    ]
    reading = ""
    if path.exists():                                  # keep the hand-written reading section
        old = path.read_text(encoding="utf-8")
        if "## Reading" in old:
            reading = old[old.index("## Reading"):]
    path.write_text("\n".join(lines) + ("\n" + reading if reading else ""), encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=config.LLM_MODEL if config.LLM_MODEL != "qwen2.5vl:3b" else "gemma3:4b")
    ap.add_argument("--report-only", action="store_true", help="rebuild the .md from results/p2_agent.csv, no new run")
    a = ap.parse_args(argv)
    if a.report_only:
        df = pd.read_csv(RESULTS / "p2_agent.csv")
    else:
        rows = run_all("expert", a.model) + run_all("agent", a.model)
        df = pd.DataFrame(rows)
        RESULTS.mkdir(exist_ok=True)
        df = df.drop(columns=["said"]).assign(tools=df.tools.map(" ".join), contacts=df.contacts.map(" ".join))
        df.to_csv(RESULTS / "p2_agent.csv", index=False)
    summary = summarise(df)
    print(summary.to_string(index=False))
    write_md(df, summary, a.model, RESULTS / "p2_agent.md")


if __name__ == "__main__":
    main()
