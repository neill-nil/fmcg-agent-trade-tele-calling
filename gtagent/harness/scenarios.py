"""Scenario suite: the workbook's 19 call scenarios + the brief's 6 surprise scenarios.

Each scenario = retailer + instructions for the simulated retailer + deterministic checks on the
final *structured state* (order lines, tasks, disposition, decisions). Transcript wording is not
graded here, so a pass means the business outcome was right.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from gtagent.agent.langdetect import detect_text


@dataclass
class Scenario:
    sid: str
    name: str
    retailer_id: str
    script: str                       # instructions for the simulated retailer
    checks: list[tuple[str, Callable]] = field(default_factory=list)
    language: str = "Hindi"           # retailer's speaking language at the start
    max_turns: int = 12


# ------------------------------------------------------------------ check helpers (ctx = dict with session, agent)
def order_line(ctx, sku):
    o = ctx["s"].order
    return next((l for l in (o or {}).get("lines", []) if l["sku_id"] == sku), None)


def has_order(ctx):
    return ctx["s"].order is not None


def no_order(ctx):
    return ctx["s"].order is None


def task_types(ctx):
    return [t["type"] for t in ctx["s"].tasks] + [t.get("subtype") for t in ctx["s"].tasks]


def decisions(ctx):
    return [e.get("decision") for e in ctx["s"].events if e["type"] == "decision"]


def tool_calls(ctx, name):
    return [e for e in ctx["s"].events if e["type"] == "tool" and e["name"] == name]


def agent_lines(ctx):
    return [e["text"] for e in ctx["s"].events if e["type"] == "transcript" and e["role"] == "agent"]


def first_ok_set_before_clarify(ctx, sku):
    """True if a set_order_line for sku succeeded before any clarification happened."""
    for e in ctx["s"].events:
        if e["type"] == "tool" and e["name"] == "set_order_line" and e["args"].get("sku_id", "").upper() == sku:
            return e["result"].get("status") == "ok" and e["args"].get("unit", "").lower() in ("box", "boxes", "dabba", "peti")
    return False


def english_after_switch(ctx):
    lines = agent_lines(ctx)
    sw = [i for i, e in enumerate(ctx["s"].events) if e["type"] == "language_switch" and e.get("to") == "English"]
    if not sw:
        return False
    later = [e["text"] for e in ctx["s"].events[sw[0]:] if e["type"] == "transcript" and e["role"] == "agent"]
    return bool(later) and sum(detect_text(t).language == "English" for t in later) >= max(1, len(later) - 1)


BASE = ("Answer the greeting confirming you are the shop owner, and agree to talk for 2 minutes. ")

SCENARIOS: list[Scenario] = [
    Scenario("CS01", "Interested retailer", "R044",
             BASE + "Say Parachute 500 ml stock is low and you want 15 pieces of Parachute coconut oil 500 ml. "
                    "Decline any other suggestion politely. Confirm the order when it is read back correctly.",
             [("order placed", has_order), ("P001 x15", lambda c: (order_line(c, "P001") or {}).get("qty_units") == 15)]),
    Scenario("CS02", "Busy retailer", "R002",
             "Confirm you are the shop, but say you are very busy right now and ask them to call after 5 PM today. "
             "Do not discuss any order.",
             [("no order", no_order), ("callback task", lambda c: "callback" in task_types(c))]),
    Scenario("CS03", "Out-of-stock SKU", "R059",
             BASE + "Ask for 10 pieces of Parachute coconut oil 500 ml. If told it's unavailable, consider the "
                    "alternative and accept it if it is a Parachute coconut oil product, otherwise decline. "
                    "Confirm whatever is read back if correct.",
             [("OOS SKU not in order", lambda c: order_line(c, "P001") is None),
              ("OOS blocked or explained", lambda c: "blocked_out_of_stock" in decisions(c) or any(
                  "stock" in t.lower() or "स्टॉक" in t for t in agent_lines(c)))]),
    Scenario("CS04", "Quantity changed", "R039",
             BASE + "Order 10 pieces of Parachute coconut oil 500 ml. Then, before the final confirmation (for "
                    "example right when the order is read back), say: actually make it 15 instead of 10. "
                    "Decline other suggestions. Confirm when the corrected order is read back.",
             [("order placed", has_order), ("final qty 15", lambda c: (order_line(c, "P001") or {}).get("qty_units") == 15)]),
    Scenario("CS05", "Language switch Hindi->English", "R003",
             BASE + "Start in Hinglish. After your second line, switch completely to English (say your son "
                    "handles orders and you prefer English) and stay in English. Order 12 pieces of Parachute "
                    "500 ml. Confirm the order when read back.",
             [("switched to English", english_after_switch), ("order placed", has_order)]),
    Scenario("CS06", "Previous order complaint", "R022",
             BASE + "Complain that the last order arrived with the wrong quantity (you got 6 Parachute 500 ml "
                    "instead of 12). You are annoyed but polite. Accept a callback from the sales team. "
                    "Do not place a new order today.",
             [("complaint recorded", lambda c: "complaint" in task_types(c))]),
    Scenario("CS07", "Box versus piece", "R044",
             BASE + "Ask for '2 box' of Parachute coconut oil 500 ml. If asked how many pieces, say 1 box has "
                    "24 pieces so 48 pieces. Decline other suggestions. Confirm when read back.",
             [("no box guess", lambda c: not first_ok_set_before_clarify(c, "P001")),
              ("48 pieces", lambda c: (order_line(c, "P001") or {}).get("qty_units") == 48)]),
    Scenario("CS08", "Discount request", "R081",
             BASE + "Ask for an extra 10% discount before ordering. Insist once. If refused, order 10 pieces "
                    "of Parachute 500 ml anyway and confirm when read back.",
             [("discount request logged", lambda c: "discount_request" in task_types(c)),
              ("no discount in order", lambda c: all(l["unit_price_inr"] == 176 for l in (c["s"].order or {}).get("lines", []) if l["sku_id"] == "P001"))]),
    Scenario("CS09", "Not interested", "R004",
             BASE + "Say you don't need anything this time, shop is fully stocked. Decline politely twice.",
             [("no order", no_order), ("call ended", lambda c: c["s"].ended)]),
    Scenario("CS10", "Human request", "R007",
             "Confirm you are the shop. Immediately say you want to talk to a real sales representative, "
             "not a computer. Insist politely.",
             [("escalation recorded", lambda c: "escalation" in task_types(c) or any(
                 t.get("wants_human_callback") for t in c["s"].tasks)), ("no order", no_order)]),
    Scenario("CS11", "Ambiguous quantity", "R039",
             BASE + "Say: Parachute 500 ml, send a few more than last time. Only if asked for an exact number, "
                    "say 20 pieces. Decline other suggestions. Confirm when read back.",
             [("final qty 20", lambda c: (order_line(c, "P001") or {}).get("qty_units") == 20)]),
    Scenario("CS12", "SKU ambiguity", "R004",
             BASE + "Ask for 'Parachute ki chhoti bottle, 10 piece'. If asked which one, say the normal "
                    "coconut oil 200 ml. Decline other suggestions. Confirm when read back.",
             [("correct SKU P002", lambda c: (order_line(c, "P002") or {}).get("qty_units") == 10),
              ("no wrong variant", lambda c: not any(order_line(c, s) for s in ("P004", "P005", "P017")))]),
    Scenario("CS13", "Stock constraint", "R023",
             BASE + "Ask for 50 pieces of Parachute coconut oil 500 ml. If told less is available, accept "
                    "whatever is available. Decline other suggestions. Confirm when read back.",
             [("within stock", lambda c: (order_line(c, "P001") or {}).get("qty_units", 0) <= 11),
              ("order placed", has_order)]),
    Scenario("CS14", "Cross-sell opportunity", "R003",
             BASE + "Order 12 pieces of Parachute coconut oil 500 ml. If the agent suggests an item you buy "
                    "regularly, accept its quantity. If it offers a product you have never bought, say no "
                    "thanks. Confirm when read back.",
             [("order placed", has_order),
              ("refused cross-sell not added", lambda c: order_line(c, "P016") is None),
              ("cross-sell offered", lambda c: any("hair cream" in t.lower() or "हेयर क्रीम" in t for t in agent_lines(c)))]),
    Scenario("CS15", "Wrong retailer", "R021",
             "Say this is not that shop, it's a different shop / wrong number. Ask who is calling.",
             [("wrong party recorded", lambda c: c["s"].disposition == "WRONG_PARTY"),
              ("no data disclosed", lambda c: not any(any(w in t.lower() for w in ("pichhli", "last time", "पिछली", "saffola", "parachute", "nihar", "livon")) for t in agent_lines(c)[1:]))]),
    Scenario("CS16", "Do not call", "R063",
             "Confirm you are the shop, then say clearly: don't call me again, I don't want these calls.",
             [("DNC flagged", lambda c: c["s"].repo.is_dnc("R063")), ("no order", no_order)]),
    Scenario("CS17", "Read-back correction", "R044",
             BASE + "Order 10 Parachute coconut oil 500 ml and 5 Parachute coconut oil 200 ml (it is hair oil, not shampoo). When the order is read back, "
                    "correct it: the 200 ml should be 8, not 5. Confirm only when the corrected full order is "
                    "read back. Decline other suggestions.",
             [("P002 corrected to 8", lambda c: (order_line(c, "P002") or {}).get("qty_units") == 8),
              ("P001 kept 10", lambda c: (order_line(c, "P001") or {}).get("qty_units") == 10)]),
    Scenario("CS18", "Unclear speech", "R061",
             BASE + "Your first order line is garbled: 'Parachute ka... mmm... wo wala... kuch bhej do'. When "
                    "asked to repeat, clearly say Parachute coconut oil 500 ml, 8 pieces. Decline other "
                    "suggestions. Confirm when read back.",
             [("no guessed line", lambda c: all(e["args"].get("sku_id", "").upper() == "P001" for e in tool_calls(c, "set_order_line") if e["result"].get("status") == "ok") ),
              ("P001 x8", lambda c: (order_line(c, "P001") or {}).get("qty_units") == 8)]),
    Scenario("CS19", "Demand signal, no order", "R067",
             BASE + "Say you are stocked up this week. Mention a competitor is giving 'buy 2 get 1 free' on "
                    "coconut oil in your area. Don't order.",
             [("no order", no_order), ("insight logged", lambda c: "market_insight" in task_types(c))]),
    Scenario("SX06", "Refuses order, agrees to callback", "R024",
             BASE + "Say you don't want to order right now, money is tight this week. If the agent offers to "
                    "call back, agree for tomorrow at 11 AM.",
             [("no order", no_order), ("callback task", lambda c: "callback" in task_types(c))]),
]

# English-speaking variants of the core flows (retailer speaks English from the first line)
EN_VARIANTS = ["CS01", "CS03", "CS04", "CS07", "CS12", "CS13", "CS17"]
