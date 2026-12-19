import json
import subprocess
import sys
from pathlib import Path

import pytest

from semcache.cache import LLMResult
from semcache.replay import replay
from semcache.report import price, summarize, to_markdown

ROOT = Path(__file__).resolve().parents[1]


def test_price_uses_model_rate_then_default():
    rates = {"small": {"input": 0.15, "output": 0.6}, "default": {"input": 1.0, "output": 4.0}}
    assert price("small", 1_000_000, 0, rates) == pytest.approx(0.15)
    assert price("unknown", 0, 1_000_000, rates) == pytest.approx(4.0)


def test_summary_counts_hits_and_savings(cache):
    ask = cache.wrap(lambda m, p: LLMResult("x", 1000, 500))
    for q in ["refund policy", "What is your refund policy?", "refund policy", "shipping time"]:
        ask("t1", "small", q)
    s = summarize(cache.store.events(), {"small": {"input": 1.0, "output": 2.0}})
    t = s["total"]
    assert (t["requests"], t["hits"], t["misses"]) == (4, 2, 2)
    assert t["tokens_saved"] == 3000
    assert t["usd_saved"] == pytest.approx(2 * (1000 * 1.0 + 500 * 2.0) / 1e6)
    assert "| **total** | 4 | 2 | 50.0% |" in to_markdown(s)


def _records():
    rows = []
    for i in range(6):
        rows.append({"tenant": "a", "model": "m", "prompt": f"Where is my order {1000 + i}?",
                     "intent": f"order_{i}", "response": f"order {i}", "tokens_in": 10, "tokens_out": 5})
        rows.append({"tenant": "a", "model": "m", "prompt": "How do I reset my password?",
                     "intent": "reset", "response": "link", "tokens_in": 10, "tokens_out": 5})
    return rows


def test_guards_prevent_wrong_answers_in_replay():
    unguarded = replay(_records(), 0.6, guards=False)
    guarded = replay(_records(), 0.6, guards=True)
    assert unguarded.wrong_hits > 0
    assert guarded.wrong_hits == 0
    assert guarded.hits == 5  # the repeated password question only


def test_cli_sweep_recommends_threshold(tmp_path):
    log = tmp_path / "log.jsonl"
    log.write_text("\n".join(json.dumps(r) for r in _records()))
    out = subprocess.run([sys.executable, "-m", "semcache", "sweep", str(log)],
                         capture_output=True, text=True, cwd=ROOT)
    assert out.returncode == 0, out.stderr
    assert "Recommended threshold" in out.stdout


def test_cli_replay_json(tmp_path):
    log = tmp_path / "log.jsonl"
    log.write_text("\n".join(json.dumps(r) for r in _records()))
    out = subprocess.run([sys.executable, "-m", "semcache", "replay", str(log), "--format", "json"],
                         capture_output=True, text=True, cwd=ROOT)
    data = json.loads(out.stdout)
    assert data["total"]["requests"] == 12 and data["wrong_hits"] == 0
