"""Operator briefing generator: LLM with a rule-based fallback.

The language model only explains decisions that the deterministic rules have
already made. It never changes a priority, an action or a collection flag.
"""

import os

MODEL_NAME = "llama-3.3-70b-versatile"

SYSTEM_PROMPT = (
    "You write short operational briefings for a municipal waste collection "
    "dispatcher. Priorities and actions were already decided by deterministic "
    "rules. Do not change, question or re-rank them. Use only the data given. "
    "Write exactly four bullet points, in this order: 1) safety alerts, "
    "2) high-priority bins, 3) route summary, 4) bins that can wait. "
    "Keep each bullet under 30 words."
)


def _decision_line(decision):
    return (
        f"{decision['bin_id']}: fill {decision['current_fill']:.0f}%, "
        f"waste {decision['waste_type']}, priority {decision['priority']}, "
        f"action {decision['action']}, reason: {decision['reason']}"
    )


def build_user_prompt(decisions, route_info):
    """Summarize the decisions and the route for the language model."""
    lines = "\n".join(f"- {_decision_line(d)}" for d in decisions)
    route_order = route_info.get("optimized_route_bin_ids") or []
    order_text = " -> ".join(route_order) if route_order else "none"
    total = route_info.get("total_distance_km", 0.0)
    return (
        f"Container decisions:\n{lines}\n\n"
        f"Route order: {order_text}\n"
        f"Round-trip distance: {total} km (straight-line Haversine distance)."
    )


def template_briefing(decisions, route_info):
    """Rule-based briefing used when the LLM is unavailable."""
    critical = [d for d in decisions if d["priority"] == "CRITICAL"]
    high = [d for d in decisions if d["priority"] == "HIGH"]
    deferred = [d for d in decisions if not d["collection_required"]]
    route_order = route_info.get("optimized_route_bin_ids") or []
    total = route_info.get("total_distance_km", 0.0)

    if critical:
        safety = "; ".join(
            f"{d['bin_id']} ({d['waste_type']}): {d['reason']}" for d in critical
        )
    else:
        safety = "no critical containers."

    if high:
        high_text = ", ".join(
            f"{d['bin_id']} ({d['current_fill']:.0f}%)" for d in high
        )
    else:
        high_text = "none."

    if route_order:
        route_text = (
            f"visit {' -> '.join(route_order)}; round trip {total} km."
        )
    else:
        route_text = "no collection stops planned."

    wait_text = ", ".join(d["bin_id"] for d in deferred) or "none"

    return "\n".join([
        f"- **Safety:** {safety}",
        f"- **High priority:** {high_text}",
        f"- **Route:** {route_text}",
        f"- **Can wait:** {wait_text}",
    ])


def generate_briefing(decisions, route_info, api_key=None):
    """Return (text, source, note).

    source is "llm" when the Groq model answered, otherwise "template".
    note explains any fallback, and is None when the LLM answered.
    """
    fallback = template_briefing(decisions, route_info)
    key = api_key or os.environ.get("GROQ_API_KEY")

    if not key:
        return fallback, "template", (
            "No GROQ_API_KEY was found, so the rule-based briefing is shown."
        )

    try:
        from groq import Groq

        client = Groq(api_key=key)
        response = client.chat.completions.create(
            model=MODEL_NAME,
            temperature=0.2,
            max_tokens=400,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",
                 "content": build_user_prompt(decisions, route_info)},
            ],
        )
        text = response.choices[0].message.content.strip()
        if not text:
            raise ValueError("empty response")
        return text, "llm", None
    except Exception as exc:
        return fallback, "template", (
            f"The LLM call failed ({type(exc).__name__}), so the "
            "rule-based briefing is shown."
        )
