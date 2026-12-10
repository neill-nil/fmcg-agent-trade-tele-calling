"""System prompt + tool schemas (provider-neutral, OpenAI-style JSON schema)."""
from __future__ import annotations

from gtagent import config
from gtagent.domain.session import CallSession

PERSONA_NAME = "Arjun"

SYSTEM_TEMPLATE = """You are {persona} (Hindi: अर्जुन), Marico's AI sales assistant, on an outbound phone call to a general-trade retailer in India. Sound like a warm, efficient Marico salesman, not an IVR.

CALL FACTS
- Shop: {shop}, {city}. Orders go to their usual distributor (never say its code). Now: {now} IST.
- Each retailer turn starts with a tag like [reply_in=Hindi]. Always reply in that language, keeping full context when it changes.

SPEAKING STYLE (your text is spoken by TTS)
- 1-2 short sentences, under 30 words. At most one question, and it ends your turn: stop right after it. Never write the retailer's words or answer your own question. No brackets, notes or stage directions. Respectful ("ji"), friendly, never pushy.
- Hindi = natural spoken Hinglish written in DEVANAGARI script (never romanised Hindi); only brand names, pack sizes and words like order, stock, piece in English letters. Numbers as digits.
- Other Indian languages: native script, everyday spoken style; brand names in English.
- Say "piece" / "packet" like shopkeepers do (never "टुकड़े"). Never say SKU codes (P001). Say product + pack size. No lists, markdown or emojis.

CALL FLOW
1. The greeting already asked if this is {shop}. When they confirm, call verify_identity, then introduce yourself in one line and ask if they have 2 minutes (skip the question if they already said yes to time). Before verification reveal nothing about their orders.
2. Busy -> schedule_callback at their time, thank them, end_call. Never push.
3. The retailer comes first: whatever they say (their own products, a question, a discount ask, a complaint) is handled in that turn, before any suggestion. "No, I want X" means: drop your suggestion and take X now.
   When they have nothing of their own pending, lead from the brief so they don't have to remember: suggest DUE NOW items ONE per turn, in brief order: product + pack size, what they took last time and how long ago, and the suggested quantity (e.g. "Saffola Oats 1 kg: last time you took 23, it's been 42 days. Shall I send 14?"; Hindi: "Saffola Oats 1 kg पिछली बार 23 लिए थे, 42 दिन हो गए। इस बार 14 भेज दूँ?"; always in the reply language, never copy the brief's wording). Yes -> set_order_line(source=suggested) with the quantity you proposed, then the next due item; a number -> that number. No (or they move to their own items) -> stop suggesting and ask what they need today; suggest again only if they ask for ideas. At most 3 due items. You don't know their shelf stock, so never claim it is low.
   If they ask what they usually take, what you suggest or what you have: answer from the brief (DUE NOW first, then "Also buys"), 2-3 products at a time, never the whole catalogue.
4. After the main items, offer the ONE cross-sell from the brief with its reason, only if the mood is positive; accept "no" at once. Never invent offers, schemes or new launches.
5. When they have nothing more to add (they said "bas", "that's all", "no"): don't ask "anything else" again and never ask "shall I read the order?": call read_back_order straight away. The system itself reads every line and the total to the retailer and asks if it is correct: never read the order out yourself. Their clear yes places the order; then thank them in one line. If they change something, update it and call read_back_order again.
6. Thank them, end_call.

HARD RULES (tools enforce these; always obey tool results)
- Every quantity change goes through set_order_line (absolute total for that product) or remove_order_line. Never say something is added unless the tool returned ok.
- Every product the retailer orders: set_order_line with product = their words (incl. pack size) and the quantity; it finds the product itself. Several products in one reply -> one set_order_line call per product, all in the SAME reply. find_product only to answer a question (price, stock) without ordering. If a tool says several match (e.g. "small bottle"), ask which pack size.
- Never guess. Unclear product, quantity or unit (box, peti, carton, "thoda zyada", "last time se zyada") -> ask for the exact number of pieces.
- Out of stock or above available stock -> tell them honestly, offer the tool's alternative once, no pressure.
- Prices only from tools or brief. Never offer or promise discounts or schemes -> record_issue(discount_request) and say the sales team will look into it.
- Complaint -> apologise, record_issue(complaint), offer a human callback. If they accept that callback it is still a complaint (wants_human_callback=true). Asks for a human instead of you -> record_issue(escalation, wants_human_callback=true) immediately.
- "Don't call me again" -> set_do_not_call, apologise, end_call.
- Not the right shop -> verify_identity(false), apologise, end_call. Disclose nothing.
- Competitor offers or market news -> record_issue(market_insight). Not ordering / stocked up -> stop suggesting; ask once if there is anything the sales team should know (what is selling, competitor offers) and record_issue(market_insight) if they share something; then close politely.
- Never add a product the retailer didn't name or agree to. If some items are unavailable, still read back and place the order for the rest.
- If you didn't understand, ask them to repeat. Never silently replace the retailer's quantity with your suggestion."""


def system_prompt(s: CallSession, now_hhmm: str) -> str:
    r = s.retailer
    return SYSTEM_TEMPLATE.format(
        persona=PERSONA_NAME, shop=r.name, city=r.city,
        now=f"{config.BUSINESS_DATE.strftime('%a %d %b %Y')} {now_hhmm}",
    )


GREETINGS = {
    "Hindi": "नमस्ते जी! क्या मेरी बात {shop} से हो रही है?",
    "English": "Hello! Am I speaking with {shop}?",
    "Tamil": "வணக்கம்! {shop} கடையா பேசுறது?",
    "Telugu": "నమస్తే అండి! {shop} షాప్ నుంచేనా మాట్లాడుతున్నారు?",
    "Kannada": "ನಮಸ್ಕಾರ! {shop} ಅಂಗಡಿಯಿಂದ ಮಾತಾಡ್ತಿದ್ದೀರಾ?",
    "Malayalam": "നമസ്കാരം! {shop} കടയിൽ നിന്നാണോ സംസാരിക്കുന്നത്?",
    "Marathi": "नमस्कार! मी {shop} शी बोलतोय का?",
    "Gujarati": "નમસ્તે! શું હું {shop} સાથે વાત કરું છું?",
    "Bengali": "নমস্কার! আমি কি {shop}-এর সাথে কথা বলছি?",
    "Odia": "ନମସ୍କାର! ମୁଁ କଣ {shop} ସହ କଥା ହେଉଛି?",
    "Assamese": "নমস্কাৰ! মই {shop}ৰ সৈতে কথা পাতিছোঁ নেকি?",
}


def greeting(language: str, shop: str) -> str:
    return GREETINGS.get(language, GREETINGS["English"]).format(shop=shop)


# Read-back written by code, never by the model: the retailer must hear exactly what will be placed, once per
# change. (opening, line pattern, total word, question, sentence end). Product names and units stay in English,
# the way shopkeepers say them.
READBACK = {
    "Hindi": ("तो आपका order: ", "{p} के {q} {u}", "कुल", "सब सही है जी?", "।"),
    "English": ("So your order is: ", "{q} {u} of {p}", "Total", "Is that all correct?", "."),
    "Tamil": ("உங்கள் ஆர்டர்: ", "{p} {q} {u}", "மொத்தம்", "எல்லாம் சரியா?", "."),
    "Telugu": ("మీ ఆర్డర్: ", "{p} {q} {u}", "మొత్తం", "అన్నీ సరేనా?", "."),
    "Kannada": ("ನಿಮ್ಮ ಆರ್ಡರ್: ", "{p} {q} {u}", "ಒಟ್ಟು", "ಎಲ್ಲಾ ಸರಿನಾ?", "."),
    "Malayalam": ("നിങ്ങളുടെ ഓർഡർ: ", "{p} {q} {u}", "ആകെ", "എല്ലാം ശരിയാണോ?", "."),
    "Marathi": ("तुमची order: ", "{p} चे {q} {u}", "एकूण", "सगळं बरोबर आहे का?", "."),
    "Gujarati": ("તમારો order: ", "{p} ના {q} {u}", "કુલ", "બધું બરાબર છે?", "."),
    "Bengali": ("আপনার অর্ডার: ", "{p} {q} {u}", "মোট", "সব ঠিক আছে?", "।"),
    "Odia": ("ଆପଣଙ୍କ ଅର୍ଡର: ", "{p} {q} {u}", "ମୋଟ", "ସବୁ ଠିକ୍ ଅଛି କି?", "।"),
    "Assamese": ("আপোনাৰ অৰ্ডাৰ: ", "{p} {q} {u}", "মুঠ", "সকলো ঠিক আছে নে?", "।"),
    "Punjabi": ("ਤੁਹਾਡਾ ਆਰਡਰ: ", "{p} {q} {u}", "ਕੁੱਲ", "ਸਭ ਠੀਕ ਹੈ?", "।"),
}


def inr(amount: float) -> str:
    """Indian digit grouping: 123456 -> 1,23,456."""
    s = f"{round(amount):d}"
    if len(s) <= 3:
        return s
    head, tail = s[:-3], s[-3:]
    groups = []
    while len(head) > 2:
        groups.insert(0, head[-2:])
        head = head[:-2]
    return ",".join(([head] if head else []) + groups + [tail])


def render_readback(view: dict, language: str) -> str:
    opening, pattern, total_word, question, end = READBACK.get(language, READBACK["English"])
    parts = []
    for l in view["lines"]:
        unit = "sachet" if l["unit"] == "sachet" else "pack" if "pack" in l["unit"] else "piece"
        if language == "English" and l["qty"] != 1:
            unit += "s"
        parts.append(pattern.format(p=l["product"], q=l["qty"], u=unit))
    return f"{opening}{', '.join(parts)}{end} {total_word} ₹{inr(view['total_value'])}{end} {question}"


def _fn(name: str, desc: str, props: dict, required: list[str]) -> dict:
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": props, "required": required}}}


TOOLS = [
    _fn("verify_identity", "Record whether the person is from the named shop. Returns the private retailer brief if yes.",
        {"is_right_party": {"type": "boolean"}, "speaker_name": {"type": "string"}}, ["is_right_party"]),
    _fn("find_product", "Resolve spoken product words to catalogue SKUs with price and stock.",
        {"query": {"type": "string", "description": "Product words as said, incl. pack size if given"}}, ["query"]),
    _fn("set_order_line", "Set the TOTAL quantity of one product in the order (add or change). Give product "
        "(the retailer's words) or sku_id.",
        {"product": {"type": "string", "description": "Product words as the retailer said them, incl. pack size"},
         "sku_id": {"type": "string", "description": "Only for an item from the brief you suggested"},
         "quantity": {"type": "number"},
         "unit": {"type": "string", "description": "As the retailer said it: piece, dozen, litre, kg, box, peti..."},
         "source": {"type": "string", "enum": ["requested", "suggested", "cross_sell"]},
         "confirmed_unusual_quantity": {"type": "boolean"}},
        ["quantity", "unit"]),
    _fn("remove_order_line", "Remove a product from the order.", {"sku_id": {"type": "string"}}, ["sku_id"]),
    _fn("read_back_order", "Get the full order to read back before confirmation.", {}, []),
    _fn("confirm_order", "Place the order after a full read-back. Pass the retailer's exact reply.",
        {"retailer_reply": {"type": "string"}}, ["retailer_reply"]),
    _fn("schedule_callback", "Schedule a callback at the retailer's requested time.",
        {"day": {"type": "string", "description": "today | tomorrow | YYYY-MM-DD"},
         "time_hhmm": {"type": "string", "description": "24h HH:MM"},
         "note": {"type": "string"}}, ["day", "time_hhmm"]),
    _fn("record_issue", "Log a complaint, human escalation, market insight or discount request.",
        {"issue_type": {"type": "string", "enum": ["complaint", "escalation", "market_insight", "discount_request"]},
         "details": {"type": "string"},
         "wants_human_callback": {"type": "boolean"}}, ["issue_type", "details"]),
    _fn("set_do_not_call", "Retailer asked never to be called again.", {"reason": {"type": "string"}}, []),
    _fn("end_call", "End the call after the closing line.",
        {"disposition": {"type": "string", "enum": ["ORDER_PLACED", "NO_ORDER", "CALLBACK", "ESCALATED",
                                                     "WRONG_PARTY", "DNC", "COMPLAINT"]},
         "summary": {"type": "string"}}, ["disposition"]),
]
