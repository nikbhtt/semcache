"""Writes examples/support_log.jsonl: a synthetic support-bot prompt log.

Two tenants (shop-a, shop-b), paraphrased questions with intent labels, and
order-specific questions that must never share an answer.
"""
import json
import random
from pathlib import Path

INTENTS = {
    "reset_password": ["How do I reset my password?", "how to reset password", "Reset my password please",
                       "I forgot my password, how do I reset it?", "password reset steps"],
    "refund_policy": ["What is your refund policy?", "refund policy", "Can you explain the refund policy?",
                      "what's the refund policy for returns", "Tell me the refund policy"],
    "shipping_time": ["How long does shipping take?", "shipping time to Delhi", "How many days for shipping?",
                      "what is the shipping time", "How long does standard shipping take?"],
    "cancel_order": ["How do I cancel my order?", "cancel an order", "Steps to cancel my order",
                     "I want to cancel my order, how?", "how can I cancel the order"],
    "change_address": ["How do I change my delivery address?", "change delivery address",
                       "update my delivery address", "Can I change the delivery address after ordering?"],
    "payment_methods": ["Which payment methods do you accept?", "accepted payment methods",
                        "Do you accept UPI payment methods?", "what payment methods can I use"],
}


def main(out: str = "examples/support_log.jsonl", n: int = 400, seed: int = 7) -> None:
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        tenant = rng.choice(["shop-a", "shop-b"])
        if rng.random() < 0.2:
            order = rng.randint(1000, 9999)
            prompt = rng.choice([f"What is the status of order {order}?", f"Where is my order {order}?"])
            intent = f"order_status_{order}"
        else:
            intent = rng.choice(sorted(INTENTS))
            prompt = rng.choice(INTENTS[intent])
        rows.append({"tenant": tenant, "model": "gpt-4o-mini", "prompt": prompt, "intent": intent,
                     "response": f"[{tenant}] answer for {intent}",
                     "tokens_in": rng.randint(350, 900), "tokens_out": rng.randint(120, 400)})
    Path(out).write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    Path("examples/rates.json").write_text(json.dumps(
        {"gpt-4o-mini": {"input": 0.15, "output": 0.60}, "default": {"input": 1.0, "output": 4.0}}, indent=2) + "\n")
    print(f"wrote {out} ({len(rows)} prompts)")


if __name__ == "__main__":
    main()
