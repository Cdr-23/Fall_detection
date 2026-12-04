"""B23 - Impact of the project 2 system, on top of the project 1 impact model (src/impact.py).

  s = image clears a false alert (measured, section 7.1, raw images)
      x person answers (hypothesis) x answer classified ok (hypothesis until section 7.2)
      x the agent closes when both proofs are there (measured in the simulator, section 7.3)
  m = image says not_fall on a real fall (measured, section 7.1)
      x person says ok (hypothesis) x classified ok (hypothesis until section 7.2)
  project 2 = project 1 with false alerts x (1 - s) and detection rate x (1 - m).

Parameters: config/impact.yaml (project 1, read only) + project2/config/impact_p2.yaml.
Outputs: project2/results/p2_impact.md and p2_impact.csv.   Usage: python -m eval.impact_p2
"""
import sys
from pathlib import Path

import pandas as pd
import yaml

P2 = Path(__file__).resolve().parents[1]
if str(P2) not in sys.path:
    sys.path.insert(0, str(P2))

from fallagent import config            # noqa: E402  (puts project 1's src/ on sys.path)
import impact as p1                     # noqa: E402  src/impact.py, read only

RESULTS = P2 / "results"
CFG2 = yaml.safe_load((P2 / "config" / "impact_p2.yaml").read_text(encoding="utf-8"))


def base_params() -> dict:
    return {k: p1.CFG[k]["value"] for k in p1.PARAMS}


def measured() -> dict:
    """Factors measured by the evaluations (counts kept for the report)."""
    vis = pd.read_csv(RESULTS / "p2_visual_alerts.csv")
    raw = vis[vis.variant == config.VISUAL_VARIANT] if config.VISUAL_VARIANT in set(vis.variant) else vis[vis.variant == "raw"]
    fa, falls = raw[raw.truth == "false_alert"], raw[raw.truth == "fall"]
    clears = lambda d: int(((d.verdict == "not_fall") & d.confidence.isin(["medium", "high"])).sum())  # noqa: E731
    agent = pd.read_csv(RESULTS / "p2_agent.csv")
    agent = agent[(agent.policy == "agent") & (agent.expected == "closed_false_alarm")]
    return {
        "image_clears_false_alert": (clears(fa), len(fa)),
        "image_not_fall_on_real_fall": (clears(falls), len(falls)),
        "agent_closes_with_both_proofs": (int((agent.outcome == "closed_false_alarm").sum()), len(agent)),
        "datasets": ", ".join(sorted(raw.dataset.unique())),
        "variant": raw.variant.iloc[0] if len(raw) else "raw",
    }


def shares(meas: dict, h: dict, image_clears: float | None = None) -> tuple[float, float]:
    rate = lambda t: t[0] / t[1] if t[1] else 0.0      # noqa: E731
    img_fa = rate(meas["image_clears_false_alert"]) if image_clears is None else image_clears
    s = img_fa * h["answers_when_false_alert"] * h["ok_classified_ok"] * rate(meas["agent_closes_with_both_proofs"])
    m = rate(meas["image_not_fall_on_real_fall"]) * (
        h["says_ok_after_real_fall"] * h["ok_classified_ok"] + (1 - h["says_ok_after_real_fall"]) * h["needs_help_classified_ok"])
    return s, m


def project2(p: dict, s: float, m: float) -> dict:
    q = {**p, "false_alerts_per_person_day": p["false_alerts_per_person_day"] * (1 - s),
         "detection_rate": p["detection_rate"] * (1 - m)}
    return p1.compute(q)


def main():
    p = base_params()
    meas = measured()
    hyp = {k: CFG2[k]["value"] for k in ("answers_when_false_alert", "ok_classified_ok", "says_ok_after_real_fall",
                                         "needs_help_classified_ok")}
    rows = []
    r1 = p1.compute(p)
    rows.append({"case": "project 1 alone", "s": 0.0, "m": 0.0, **r1})
    s, m = shares(meas, hyp)
    rows.append({"case": "project 2, measured image check", "s": s, "m": m, **project2(p, s, m)})
    for k in ("answers_when_false_alert", "ok_classified_ok"):           # one at a time, low / high
        for end in ("low", "high"):
            sk, mk = shares(meas, {**hyp, k: CFG2[k][end]})
            rows.append({"case": f"project 2, {k} = {CFG2[k][end]}", "s": sk, "m": mk, **project2(p, sk, mk)})
    for x in CFG2["what_if_image_clears"]:
        sx, mx = shares(meas, hyp, image_clears=x)
        rows.append({"case": f"WHAT IF the image check cleared {x:.0%} of false alerts", "s": sx, "m": mx,
                     **project2(p, sx, mx)})
    df = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / "p2_impact.csv", index=False)

    fmt = lambda t: f"{t[0]}/{t[1]}"                    # noqa: E731
    table = ["| case | s (false alerts closed) | m (real falls closed) | false alerts to the operator / year "
             "| net value / person / year (EUR) | break-even false alerts / person / day |", "|---|---|---|---|---|---|"]
    for r in df.itertuples():
        fa_op = r.false_alerts
        table.append(f"| {r.case} | {r.s:.1%} | {r.m:.1%} | {fa_op:,.0f} | {r.net_per_person_eur:,.1f} | "
                     f"{r.break_even_false_alerts_per_day / (1 - r.s) if r.s < 1 else float('inf'):.3f} |")
    lines = [
        "# B23 - Impact of the project 2 system (on top of the project 1 model)",
        "",
        "Project 1 parameters: `config/impact.yaml` (central values, 1,000 people, one year), unchanged.",
        "Project 2 parameters: `project2/config/impact_p2.yaml`. Formula: `eval/impact_p2.py`.",
        "",
        "## Factors",
        "",
        "| factor | value | source |", "|---|---|---|",
        f"| image check clears a false alert (not_fall, medium/high) | {fmt(meas['image_clears_false_alert'])} | "
        f"measured, section 7.1, {meas['datasets']}, `{meas['variant']}` images |",
        f"| image check says not_fall on a real fall | {fmt(meas['image_not_fall_on_real_fall'])} | measured, section 7.1 |",
        f"| agent closes when both proofs are there | {fmt(meas['agent_closes_with_both_proofs'])} | "
        "measured in the simulator, section 7.3 |",
        *[f"| {k} | {CFG2[k]['value']} ({CFG2[k]['low']}-{CFG2[k]['high']}) | hypothesis"
          f"{'; pending ' + CFG2[k]['pending'] if CFG2[k].get('pending') else ''} |" for k in hyp],
        "",
        "## Result",
        "",
        *table,
        "",
        "The break-even column is the false-alert rate of the camera (before the agent) at which the net "
        "value is zero: closing a share s of false alerts multiplies it by 1 / (1 - s).",
        "",
    ]
    path = RESULTS / "p2_impact.md"
    reading = ""
    if path.exists() and "## Reading" in path.read_text(encoding="utf-8"):
        old = path.read_text(encoding="utf-8")
        reading = old[old.index("## Reading"):]
    path.write_text("\n".join(lines) + ("\n" + reading if reading else ""), encoding="utf-8")
    print("\n".join(table))


if __name__ == "__main__":
    main()
