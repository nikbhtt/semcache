"""Command line: replay a prompt log, report savings, sweep thresholds."""
from __future__ import annotations

import argparse
import json
import sys

from .replay import read_log, replay, sweep
from .report import DEFAULT_RATES, summarize, to_json, to_markdown


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="semcache", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("replay", help="replay a JSONL prompt log through the cache")
    r.add_argument("log")
    r.add_argument("--threshold", type=float, default=0.85)
    r.add_argument("--rates", help="JSON file: {model: {input: usd_per_1M, output: usd_per_1M}}")
    r.add_argument("--format", choices=["markdown", "json"], default="markdown")
    s = sub.add_parser("sweep", help="hit rate vs wrong-answer rate across thresholds (needs intent labels)")
    s.add_argument("log")
    s.add_argument("--thresholds", default="0.6,0.7,0.75,0.8,0.85,0.9,0.95")
    s.add_argument("--no-guards", action="store_true", help="turn off entity guards (to see why they matter)")
    s.add_argument("--max-wrong", type=float, default=0.01, help="acceptable share of wrong hits")
    args = p.parse_args(argv)

    records = read_log(args.log)
    if args.cmd == "replay":
        rates = DEFAULT_RATES
        if args.rates:
            with open(args.rates, encoding="utf-8") as fh:
                rates = json.load(fh)
        res = replay(records, args.threshold)
        summary = summarize(res.cache.store.events(), rates)
        if args.format == "json":
            summary["wrong_hits"] = res.wrong_hits
            print(to_json(summary))
        else:
            print(f"threshold {args.threshold}: {res.hits}/{res.requests} hits, {res.wrong_hits} wrong\n")
            print(to_markdown(summary))
        return 0

    ths = [float(x) for x in args.thresholds.split(",")]
    results = sweep(records, ths, guards=not args.no_guards)
    print("| threshold | hit rate | wrong hits | wrong rate |\n|---:|---:|---:|---:|")
    for res in results:
        print(f"| {res.threshold:.2f} | {res.hit_rate:.1%} | {res.wrong_hits} | {res.wrong_rate:.1%} |")
    ok = [x for x in results if x.wrong_rate <= args.max_wrong]
    if not ok:
        print(f"\nNo threshold keeps wrong hits at or below {args.max_wrong:.1%}.", file=sys.stderr)
        return 1
    best = max(ok, key=lambda x: (x.hit_rate, x.threshold))
    print(f"\nRecommended threshold: {best.threshold:.2f} "
          f"(hit rate {best.hit_rate:.1%}, wrong rate {best.wrong_rate:.1%})")
    return 0
