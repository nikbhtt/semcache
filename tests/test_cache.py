import numpy as np

from semcache import HashingEmbedder, SemanticCache, SQLiteStore
from semcache.cache import LLMResult
from semcache.guards import veto_reason


def test_embedder_is_unit_length_and_deterministic():
    e = HashingEmbedder()
    a, b = e(["Reset my password", "Reset my password"])
    assert np.isclose(np.linalg.norm(a), 1.0)
    assert np.allclose(a, b)


def test_paraphrase_scores_higher_than_unrelated_question():
    e = HashingEmbedder()
    q, para, other = e(["How do I reset my password?", "password reset steps", "What is your refund policy?"])
    assert q @ para > q @ other + 0.2


def test_exact_hit_ignores_case_and_punctuation(cache):
    cache.put("t1", "m", "How do I reset my password?", "Go to Settings > Security.")
    hit = cache.get("t1", "m", "how do i reset my PASSWORD")
    assert hit and hit.exact and hit.response == "Go to Settings > Security."


def test_semantic_hit_for_paraphrase(cache):
    cache.put("t1", "m", "How do I reset my password?", "Use the reset link.")
    hit = cache.get("t1", "m", "I forgot my password, how do I reset it?")
    assert hit is not None and not hit.exact
    assert 0.6 <= hit.similarity < 1.0


def test_tenants_never_share_answers(cache):
    cache.put("shop-a", "m", "What is your refund policy?", "Shop A: 7 days")
    assert cache.get("shop-b", "m", "What is your refund policy?") is None
    assert cache.get("shop-a", "other-model", "What is your refund policy?") is None


def test_different_order_numbers_are_vetoed(cache):
    cache.put("t1", "m", "What is the status of order 1042?", "Shipped yesterday")
    assert cache.get("t1", "m", "What is the status of order 7731?") is None
    kinds = [e[2] for e in cache.store.events()]
    assert "vetoed" in kinds


def test_guards_cover_emails_and_negation():
    assert veto_reason("send it to a@x.com", "send it to b@x.com") == "emails differ"
    assert veto_reason("can I cancel the order", "I cannot cancel the order") == "negation differs"
    assert veto_reason("cancel my order please", "how to cancel my order") is None


def test_entries_expire_after_ttl(cache, clock):
    cache.put("t1", "m", "shipping time to Delhi", "3-5 days")
    clock.t += 3601
    assert cache.get("t1", "m", "shipping time to Delhi") is None


def test_lru_eviction_keeps_tenant_under_limit(clock):
    c = SemanticCache(SQLiteStore(), threshold=0.9, max_entries_per_tenant=2, clock=clock)
    c.put("t", "m", "alpha question", "A")
    clock.t += 1
    c.put("t", "m", "beta question", "B")
    clock.t += 1
    c.get("t", "m", "alpha question")  # alpha becomes recently used
    clock.t += 1
    c.put("t", "m", "gamma question", "C")
    assert c.store.count("t") == 2
    assert c.get("t", "m", "beta question") is None
    assert c.get("t", "m", "alpha question").response == "A"


def test_wrap_calls_llm_only_on_miss(cache):
    calls = []

    def llm(model, prompt):
        calls.append(prompt)
        return LLMResult(f"answer to {prompt}", 500, 200)

    ask = cache.wrap(llm)
    first = ask("t1", "m", "Which payment methods do you accept?")
    second = ask("t1", "m", "Which payment methods are accepted?")
    assert first == ("answer to Which payment methods do you accept?", False)
    assert second[1] is True and len(calls) == 1
