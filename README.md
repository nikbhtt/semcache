# semcache: a semantic cache for LLM calls

Support bots, internal copilots and FAQ assistants get the same questions again and again, worded slightly differently. Each one costs a full LLM call. **semcache** sits in front of the LLM. When a new prompt means the same as one already answered, it returns the stored answer, and it keeps track of how many tokens and dollars that saved.

The hard part of a semantic cache is not the lookup. It is never returning the wrong answer. "Where is my order 1042?" and "Where is my order 7731?" embed almost identically, so a naive cache serves one customer's order status to another. semcache vetoes those hits, isolates tenants, expires stale answers and lets you tune the threshold on your own logs before you turn it on.

> Open-source demo project. The example data is synthetic.

## What it does

- **Exact fast path:** finds the same prompt after normalising case, spacing and punctuation, with no embedding needed.
- **Semantic hit:** uses cosine similarity over embeddings with a threshold you set. It ships with a dependency-free hashing embedder (word, bigram and character-trigram features). You can plug in any `texts -> vectors` function instead, such as sentence-transformers or an embeddings API.
- **Entity guards:** refuse a hit when the numbers, email addresses, quoted strings or negation differ ("can I cancel" vs "I cannot cancel").
- **Per-tenant and per-model isolation:** the tenant and model are part of the lookup query, so one tenant can never read another tenant's answers.
- **TTL and LRU limits:** entries expire after a set time, and each tenant has a size limit so a single tenant cannot fill the store.
- **SQLite store:** keeps the entries and an event log (hit, miss or vetoed, with the similarity and the reason).
- **Savings report:** shows hit rate, exact vs semantic hits, tokens saved and USD saved per tenant, using a rate table you supply.
- **Replay and sweep CLI:** replays a real prompt log to estimate savings, and sweeps thresholds to report hit rate against wrong-answer rate (using intent labels) before you go live.

## Quick start

```bash
pip install -e ".[test]"
python examples/make_examples.py          # synthetic support-bot log, 400 prompts, 2 tenants
semcache sweep examples/support_log.jsonl
semcache replay examples/support_log.jsonl --threshold 0.6 --rates examples/rates.json
pytest -q
```

In your code:

```python
from semcache import SemanticCache, SQLiteStore
from semcache.cache import LLMResult

cache = SemanticCache(SQLiteStore("cache.db"), threshold=0.6, ttl_seconds=24 * 3600)

def call_llm(model, prompt):
    resp = client.chat(model=model, prompt=prompt)          # your LLM client
    return LLMResult(resp.text, resp.input_tokens, resp.output_tokens)

ask = cache.wrap(call_llm)
text, from_cache = ask("shop-a", "gpt-4o-mini", "How do I reset my password?")
```

## Example results (synthetic log in `examples/`)

Threshold sweep **with** entity guards:

| threshold | hit rate | wrong hits | wrong rate |
|---:|---:|---:|---:|
| 0.60 | 72.8% | 0 | 0.0% |
| 0.70 | 70.0% | 0 | 0.0% |
| 0.75 | 69.8% | 0 | 0.0% |
| 0.80 | 67.5% | 0 | 0.0% |
| 0.85 | 66.8% | 0 | 0.0% |
| 0.90 | 66.8% | 0 | 0.0% |
| 0.95 | 66.8% | 0 | 0.0% |

Recommended threshold: 0.60 (hit rate 72.8%, wrong rate 0.0%)

The same sweep **without** guards (`--no-guards`) shows why they matter: low thresholds give the wrong order status to other customers.

| threshold | hit rate | wrong hits | wrong rate |
|---:|---:|---:|---:|
| 0.60 | 93.5% | 83 | 22.2% |
| 0.70 | 81.8% | 47 | 14.4% |
| 0.75 | 80.8% | 44 | 13.6% |
| 0.80 | 68.5% | 4 | 1.5% |
| 0.85 | 67.0% | 1 | 0.4% |
| 0.90 | 66.8% | 0 | 0.0% |
| 0.95 | 66.8% | 0 | 0.0% |

Recommended threshold: 0.85 (hit rate 67.0%, wrong rate 0.4%)

Replay at threshold 0.6 with the rates in `examples/rates.json`:

```
threshold 0.6: 291/400 hits, 0 wrong

| tenant | requests | hits | hit rate | exact | vetoed matches | tokens saved | USD saved |
|---|---:|---:|---:|---:|---:|---:|---:|
| shop-a | 215 | 153 | 71.2% | 63 | 220 | 119955 | 0.0356 |
| shop-b | 185 | 138 | 74.6% | 49 | 155 | 122998 | 0.0367 |
| **total** | 400 | 291 | 72.8% | 112 | 375 | 242953 | 0.0723 |
```

"vetoed matches" counts candidate matches the guards refused. The dollar figures are small because the example model is cheap and there are only 400 prompts. The hit rate is the number to look at.

## Design choices

- **Guards before thresholds.** Raising the threshold to avoid wrong answers also throws away good hits. Entity guards stop the dangerous cases directly, so you can run a lower threshold safely.
- **Tune on your own logs.** `semcache sweep` uses intent labels to count wrong hits. Pick the threshold with the best hit rate that stays under an error budget (`--max-wrong`, default 1%).
- **Isolation in the query.** Tenant and model are part of the lookup, not a filter applied after it.
- **Brute-force cosine over numpy.** It is fast enough for tens of thousands of entries per tenant. Swap in FAISS or pgvector if you need millions.
- **No model download by default.** The hashing embedder handles reworded questions that share words. For deeper paraphrases, pass a real embedding function.

## Layout

```
semcache/embedder.py   hashing embedder + normalisation
semcache/guards.py     entity and negation vetoes
semcache/store.py      SQLite entries + event log, TTL and LRU eviction
semcache/cache.py      SemanticCache.get / put / wrap
semcache/report.py     hit rate, tokens and USD saved
semcache/replay.py     replay a log, sweep thresholds
semcache/cli.py        semcache replay | sweep
```

## License

MIT
