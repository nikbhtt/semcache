"""Hit-rate and cost-saved report from the event log."""
from __future__ import annotations

import json
from collections import defaultdict

DEFAULT_RATES = {  # USD per 1M tokens; edit rates.json to match your contract
    "default": {"input": 1.0, "output": 4.0},
}


def price(model: str, tokens_in: int, tokens_out: int, rates: dict) -> float:
    r = rates.get(model) or rates.get("default") or {"input": 0.0, "output": 0.0}
    return (tokens_in * r["input"] + tokens_out * r["output"]) / 1_000_000


def summarize(events: list[tuple], rates: dict | None = None) -> dict:
    rates = rates or DEFAULT_RATES
    per = defaultdict(lambda: {"requests": 0, "hits": 0, "exact_hits": 0, "misses": 0,
                               "vetoes": 0, "tokens_saved": 0, "usd_saved": 0.0})
    for tenant, model, outcome, _sim, reason, t_in, t_out in events:
        row = per[tenant]
        if outcome == "vetoed":
            row["vetoes"] += 1
            continue
        row["requests"] += 1
        if outcome == "hit":
            row["hits"] += 1
            row["exact_hits"] += reason == "exact"
            row["tokens_saved"] += t_in + t_out
            row["usd_saved"] += price(model, t_in, t_out, rates)
        else:
            row["misses"] += 1
    total = {"requests": 0, "hits": 0, "exact_hits": 0, "misses": 0, "vetoes": 0,
             "tokens_saved": 0, "usd_saved": 0.0}
    for row in per.values():
        for k in total:
            total[k] += row[k]
    for row in list(per.values()) + [total]:
        row["hit_rate"] = round(row["hits"] / row["requests"], 4) if row["requests"] else 0.0
        row["usd_saved"] = round(row["usd_saved"], 6)
    return {"tenants": dict(sorted(per.items())), "total": total}


def to_markdown(summary: dict) -> str:
    lines = ["| tenant | requests | hits | hit rate | exact | vetoed matches | tokens saved | USD saved |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    rows = list(summary["tenants"].items()) + [("**total**", summary["total"])]
    for name, r in rows:
        lines.append(f"| {name} | {r['requests']} | {r['hits']} | {r['hit_rate']:.1%} | {r['exact_hits']} | "
                     f"{r['vetoes']} | {r['tokens_saved']} | {r['usd_saved']:.4f} |")
    return "\n".join(lines)


def to_json(summary: dict) -> str:
    return json.dumps(summary, indent=2)
