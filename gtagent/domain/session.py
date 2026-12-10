"""CallSession: the code-enforced state of one call.

The LLM can only change the world through these methods (exposed as tools). Every rule in
the brief's README that must never be broken lives here, not in the prompt:

* identity gate          - no purchase data and no cart operations before the right party is confirmed
* stock                  - never accept a quantity above distributor stock (minus other calls' holds)
* units                  - never guess box/carton conversions
* confirmation gate      - an order can only be placed if the cart is unchanged since the last
                           full read-back AND the retailer's reply is an explicit yes
* no discounts           - there is simply no tool that can apply one
"""
from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime, time, timedelta
from typing import Callable

from gtagent import config
from gtagent.data.repo import Repo
from gtagent.domain.catalog import ProductResolver, _norm
from gtagent.domain.units import CASE_WORDS, spoken_numbers, to_selling_units
from gtagent.reco.engine import RecoEngine, RetailerReco

AFFIRMATIVE = [
    "haan", "han", "haa", "ha ji", "haanji", "hanji", "ji haan", "ji", "theek", "thik", "ठीक", "हाँ", "हां", "हा",
    "जी", "bilkul", "बिल्कुल", "confirm", "कन्फर्म", "kar do", "kar dijiye", "kardo", "कर दो", "कर दीजिए",
    "bhej do", "bhej dijiye", "भेज दो", "भेज दीजिए", "yes", "yeah", "yep", "ok", "okay", "ओके", "sure",
    "करिए", "कीजिए", "kariye", "kijiye", "दे दो", "de do", "dedo", "दीजिए", "dijiye", "देना है", "dena hai",
    "देना चाहते", "dena chahte", "place", "प्लेस", "लगा दो", "laga do", "book", "बुक",
    "go ahead", "place it", "done", "chalega", "चलेगा", "sahi hai", "सही है", "पक्का", "pakka",
    "சரி", "ஆமா", "ஆமாம்", "అవును", "సరే", "ಹೌದು", "ಸರಿ", "അതെ", "ശരി", "होय", "हो", "બરાબર", "હા",
    "হ্যাঁ", "ঠিক আছে", "ହଁ", "ঠিক", "হয়",
]
NEGATIVE = [
    "nahi", "nahin", "nai", "नहीं", "नही", "mat", "मत", "ruko", "रुको", "ruk", "wait", "no", "not", "don't",
    "dont", "cancel", "galat", "गलत", "change", "badlo", "बदलो", "abhi nahi", "ek minute", "एक मिनट",
    "இல்லை", "వద్దు", "ಬೇಡ", "വേണ്ട", "नको", "નહીં", "না", "ନା",
]


# explicit "place the order" instructions (stricter than AFFIRMATIVE: no bare "kar do", which also edits lines)
CONFIRM_CMD = ["confirm", "कन्फर्म", "place", "प्लेस", "book", "बुक", "order de", "order दे", "ऑर्डर दे",
               "order kar", "order कर", "ऑर्डर कर", "order laga", "order लगा", "ऑर्डर लगा"]


# "Is this <shop>?" -> only a real yes (or the shop's name) verifies; "Hello" / "Hello ji, kaise hain?" does not
IDENTITY_YES = [
    "haan", "han", "haa", "haanji", "hanji", "ha ji", "ji haan", "ji ha", "yes", "yeah", "yep", "speaking",
    "bol raha", "bol rahi", "बोल रहा", "बोल रही", "हाँ", "हां", "हा", "जी हाँ", "जी हां", "sahi", "सही", "right",
    "correct", "bilkul", "बिल्कुल", "ji bolo", "जी बोलिए", "जी बोलो", "बोलिए", "boliye", "haan ji",
    "ஆமா", "ஆமாம்", "அவுனு", "అవును", "అవునండి", "ಹೌದು", "ಹೌದು", "അതെ", "होय", "હા", "হ্যাঁ", "ହଁ", "হয়",
]
# the retailer asks to hear the order / to place it now: read it, don't pitch the cross-sell in between
READBACK_ASK_RX = re.compile(r"repeat|दोहरा|dohra|सुना|suna|पढ़|padh|read|confirm|कन्फर्म|place|प्लेस", re.I)
_PEER_RX = re.compile(r"(\d+) of (\d+) similar outlets buy it")


def say_reason(reason: str, language: str) -> str:
    """Peer reason in the reply language, written by code: the model turned "7 of 10" into "7 में से 10"."""
    m = _PEER_RX.search(reason)
    if not m:
        return reason
    a, b = m.group(1), m.group(2)
    local = (f"{b} में से {a} मिलती-जुलती दुकानें इसे लेती हैं" if language == "Hindi"
             else f"{a} out of every {b} similar shops buy it")
    return reason.replace(m.group(0), local)


def _has_any(text: str, words: list[str]) -> bool:
    t = re.sub(r"[।॥]", " ", text.lower())   # Devanagari danda sits inside the Indic range kept below
    t = " " + re.sub(r"[^\w\sऀ-෿']", " ", t) + " "
    return any(f" {w} " in t or (len(w) > 3 and w in t) for w in words)


def classify_confirmation(text: str) -> str:
    """'yes' | 'no' | 'unclear'. Negation wins over affirmation ("haan, par ruko" -> no), except a leading "no"
    that answers "anything else?" followed by an explicit instruction to place it ("जी नहीं, order confirm करिए")."""
    if _has_any(text, NEGATIVE):
        clauses = [c for c in re.split(r"[,;!?।॥.]+", text) if c.strip()]
        last = clauses[-1] if clauses else ""
        if (len(clauses) > 1 and _has_any(last, CONFIRM_CMD) and not _has_any(last, NEGATIVE)
                and not re.search(r"\d", last)):
            return "yes"
        return "no"
    if _has_any(text, AFFIRMATIVE):
        return "yes"
    return "unclear"


@dataclass
class CartLine:
    sku_id: str
    label: str
    qty: int
    unit: str
    unit_price: float
    source: str

    @property
    def value(self) -> float:
        return round(self.qty * self.unit_price, 2)


@dataclass
class CallSession:
    repo: Repo
    engine: RecoEngine
    retailer_id: str
    call_id: str = field(default_factory=lambda: "C" + uuid.uuid4().hex[:10].upper())
    on_event: Callable[[dict], None] | None = None

    verified: bool | None = None
    cart: dict[str, CartLine] = field(default_factory=dict)
    cart_version: int = 0
    readback_version: int | None = None
    order: dict | None = None
    order_revision: int = 0
    tasks: list[dict] = field(default_factory=list)
    disposition: str | None = None
    ended: bool = False
    events: list[dict] = field(default_factory=list)
    started_at: str = field(default_factory=lambda: datetime.now(config.IST).isoformat(timespec="seconds"))
    # What the retailer actually said. Confirmations must come from a retailer turn AFTER the agent asked,
    # never from the LLM in the same breath (it will happily ask "confirm?" and confirm it itself).
    retailer_turn: int = 0
    last_retailer_text: str | None = None
    readback_turn: int | None = None
    unusual_asked: dict[str, int] = field(default_factory=dict)
    offered_units: dict[str, int] = field(default_factory=dict)   # stock-capped qty we offered (retailer chose it)
    heard_brands: set[str] = field(default_factory=set)
    cross_sell_offered: bool = False
    recent_retailer: list[str] = field(default_factory=list)
    last_agent_text: str = ""
    agent_since_retailer: list[str] = field(default_factory=list)
    replied_to: str = ""            # everything the agent said that the retailer's latest utterance answers
    pitched: list[str] = field(default_factory=list)   # due SKUs the agent has already suggested this call
    pitch_pending: str | None = None   # due SKU suggested in the agent turn the retailer is now answering
    suggestions_off: bool = False      # retailer turned a suggestion down: no more until they ask for one
    pitch_budget: int = 3              # max due suggestions while they keep saying yes (+3 each time they ask)
    clock_hhmm: str | None = None   # call's local time (set by the agent); callbacks must be after it
    identity_reasked: bool = False     # asked "is this <shop>?" a second time after an unclear reply
    reply_lang: str = "Hindi"          # this turn's reply language (set by the agent)

    COMPLAINT_RX = re.compile(r"galat|kam aay|kam mil|sirf \d+ (aaye|mile)|damage|toot|tute|tuta|tuti|broke|leak|late aay|der se|"
                              r"expire|shikayat|complain|wrong|short|kharab|problem|issue|dikkat|pareshan|nahi aaya|"
                              r"nahi pahunch|missing|defect|quality|fake|nakli|phata|bekar|delay|galti|mistake|error|nahi mila|kam tha|"
                              r"kam the|zyada aa|alag aa|badal|wapas|return|refund|naraz|gussa|ganda|sada|sad gay|"
                              r"purana maal|seal|"
                              r"गलत|कम आ|टूट|शिकायत|देर से|खराब|ख़राब|दिक्कत|परेशान|नहीं आया|नहीं पहुँच|नहीं पहुंच|नकली|"
                              r"फटा|बेकार|एक्सपायर|प्रॉब्लम|समस्या|गलती|ग़लती|नहीं मिला|कम था|कम थे|ज़्यादा आ|ज्यादा आ|अलग आ|वापस|"
                              r"रिटर्न|नाराज़|नाराज|गुस्सा|गंदा|सड़|पुराना माल|सील", re.I)
    # "don't call me again" (CS16) - but not "not now" (time words): that is a callback
    DNC_RX = re.compile(r"(call|phone|fone|कॉल|फोन|फ़ोन)\s*(mat|मत|na|ना|nahi|नहीं)\s*(karo|kariye|karna|kijiye|करो|करिए|करना|कीजिए)|"
                        r"(dobara|phir se|दोबारा|फिर से)\s*(call|phone|कॉल|फोन|फ़ोन)\s*(mat|मत|nahi|नहीं|na|ना)|"
                        r"(aise|aisi|ye|yeh|ऐसे|ऐसी|ये|यह)\s*(calls?|कॉल(्स)?|फोन|फ़ोन)\s*(nahi|नहीं|mat|मत)|"
                        r"don'?t call|stop calling|never call|remove (my|this) number|number (hata|हटा)|"
                        r"(list|लिस्ट) se (hata|हटा)", re.I)
    NOT_NOW_RX = re.compile(r"abhi|अभी|baad|बाद|sham|shaam|शाम|subah|सुबह|\bkal\b|(?<![\u0900-\u097F])कल(?![\u0900-\u097F])|"
                            r"baje|बजे|ghante|घंटे|minute|मिनट|later|tomorrow|evening|morning|busy|बिज़ी|बिजी", re.I)
    NOT_ORDERING_RX = re.compile(r"stock (full|hai|bhara|pada)|stocked|stock mein hoon|order nahi|nahi chahiye|"
                                 r"zarurat nahi|jarurat nahi|need nothing|don'?t need|not ordering|no order|"
                                 r"स्टॉक (फुल|है|भरा|पड़ा)|ऑर्डर नहीं|नहीं चाहिए|ज़रूरत नहीं|जरूरत नहीं", re.I)
    COMPETITOR_RX = re.compile(r"competit|dusri company|doosri company|other company|दूसरी कंपनी|buy \d+ get \d+|"
                               r"\d+ ke saath \d+|dabur|bajaj|emami|patanjali|fortune|dhara|godrej|"
                               r"navratna|himalaya|डाबर|बजाज|इमामी|पतंजलि", re.I)
    DISCOUNT_RX = re.compile(r"discount|scheme|offer|sasta|saste|kam kar|kam karo|rate kam|daam kam|price kam|margin|"
                             r"chhoot|chhut|free|bonus|deal|mehnga|mahanga|costly|expensive|"
                             r"डिस्काउंट|स्कीम|ऑफर|सस्ता|सस्ते|कम कर|रेट कम|दाम कम|मार्जिन|छूट|फ्री|मुफ्त|बोनस|महंगा|महँगा",
                             re.I)
    MARKET_RX = re.compile(r"competit|company|compan|dabur|bajaj|emami|patanjali|\bhul\b|fortune|dhara|sundrop|godrej|"
                           r"navratna|clinic|himalaya|kpl|customer|grahak|demand|maang|bikta|bik raha|bik rahi|bikri|sell|"
                           r"chal raha|chal rahi|chalta|nahi chal|slow|stock|bhara|pada hai|already|enough|rate|price|daam|"
                           r"launch|naya|market|bazaar|season|festival|tyohar|shaadi|garmi|sardi|barish|paisa|money|tight|"
                           r"udhaar|udhar|credit|payment|ग्राहक|कस्टमर|कंपनी|मांग|माँग|बिक|चल रहा|चल रही|चलता|नहीं चल|स्टॉक|"
                           r"भरा|पड़ा है|दाम|रेट|बाज़ार|बाजार|नया|त्योहार|शादी|गर्मी|सर्दी|बारिश|पैसा|पैसे|उधार|पेमेंट", re.I)
    SIZE_WORDS_RX = re.compile(r"chhot|chot|bada|badi|bade|bara|small|big|large|chhoti|छोट|बड़|बडा|बडी|aadha|adha|half|आधा")

    def hear(self, text: str) -> dict | None:
        """Called by the agent loop for every retailer utterance. If it is a plain explicit yes right after the
        read-back of an unchanged cart, the order is placed HERE, by code: the single most important step of
        the call does not depend on the LLM remembering to call confirm_order."""
        prev = self.retailer_turn
        self.retailer_turn += 1
        self.last_retailer_text = text
        self.replied_to = " ".join(self.agent_since_retailer) or self.last_agent_text
        self.agent_since_retailer = []
        self._track_suggestion_reply(text)
        self.recent_retailer = (self.recent_retailer + [text])[-3:]
        brands = self.resolver._brand_of(_norm(text))
        self.heard_brands |= brands
        t = text.lower()
        if (self.cart and self.readback_turn == prev and self.readback_version == self.cart_version
                and not (self.order and self.order.get("cart_version") == self.cart_version)
                and classify_confirmation(t) == "yes" and not brands and not re.search(r"\d", t)
                and len(t.split()) <= 10):
            res = self.confirm_order(text)
            if res.get("status") == "placed":
                self.emit("decision", decision="auto_confirmed", reason="explicit yes right after read-back",
                          reply=text)
            return res
        return None

    def _live(self) -> bool:
        return self.last_retailer_text is not None

    def note_agent(self, text: str) -> None:
        """Every line the agent speaks. Guards judge a retailer's "haan" / "10" against what it answered."""
        self.last_agent_text = text
        self.agent_since_retailer.append(text)
        tl = text.lower()
        for l in self.reco.replenish:
            p = self.repo.products[l.sku_id]
            n = p.pack_size.split()[0]
            if l.sku_id not in self.pitched and p.product_name.lower() in tl and re.search(rf"(?<![\d.]){n}(?![\d.])", tl):
                self.pitched.append(l.sku_id)
                self.pitch_pending = l.sku_id

    # retailer asking for suggestions: "मैं usually क्या मंगाता हूँ?", "kuch recommend karo", "कौन से products हैं?"
    RECO_ASK_RX = re.compile(r"suggest|recommend|usually|normally|hamesha|aksar|aap (batao|bataiye|bolo)|"
                             r"kya (lu|loon|lun|le lu|mangwa|manga|mangata|mangati|leta|leti)|aur kya (hai|hain|doge|de)|"
                             r"kya (naya|chal raha|bik raha)|kaun se (product|item|saman|maal)|pichli baar kya|"
                             r"what (do|should) i|what else|what do you have|सुझा|आप (बताओ|बताइए|बोलो)|"
                             r"क्या (लूँ|लूं|मंगा|मँगा|लेता|लेती)|कौन से (product|प्रोडक्ट|आइटम|सामान|माल)|पिछली बार क्या|"
                             r"और क्या (है|हैं)", re.I)

    def _track_suggestion_reply(self, text: str) -> None:
        """Business rule in code: a suggestion turned down (or ignored for their own items) ends suggestions for the
        call, so the retailer is asked what THEY need instead of hearing a list. Asking for ideas re-opens them."""
        sku, self.pitch_pending = self.pitch_pending, None
        if self.RECO_ASK_RX.search(text):
            if self.suggestions_off or len(self.pitched) >= self.pitch_budget:
                self.pitch_budget = len(self.pitched) + 3
            self.suggestions_off = False
            return
        if not sku:
            return
        brand = self.repo.products[sku].brand.lower()
        named = self.resolver._brand_of(_norm(text))
        verdict = classify_confirmation(text.lower())
        accepted = (brand in named or verdict == "yes"
                    or (verdict != "no" and spoken_numbers(text, include_pack_sizes=False) and not named - {brand}))
        if not accepted:
            self.suggestions_off = True
            self.emit("decision", decision="suggestions_stopped", sku_id=sku, product=self.repo.products[sku].label,
                      reason="retailer declined: ask what they need; suggest again only if they ask")

    def pitch_note(self) -> str | None:
        """Which due item to suggest next, tracked in code: the LLM loses count and re-pitches the same items."""
        if not self.verified or self.readback_turn is not None or self.ended:
            return None
        heard = " ".join(self.recent_retailer)
        if self.NOT_ORDERING_RX.search(heard) and not self.cart:
            return "retailer says they are not ordering / stocked up: don't suggest products"
        if self.suggestions_off:
            return ("retailer turned the suggestion down: don't suggest anything else; ask what they need today "
                    "(suggest again only if they ask for ideas)")
        due = [l for l in self.reco.replenish if l.stock > 0]
        if not due:
            return None
        done = [l for l in due if l.sku_id in self.pitched]
        left = [l for l in due if l.sku_id not in self.pitched and l.sku_id not in self.cart]
        if len(done) >= self.pitch_budget or not left:
            return "due suggestions done: don't suggest more due items; ask if they need anything else"
        nxt = left[0]
        note = (f"next due item, only when the retailer has nothing pending: {nxt.label} (they took {nxt.last_qty} "
                f"last time, {nxt.days_since} days ago; propose {nxt.suggested_qty}; say it naturally in the reply language"
                + ("; stock is limited at the distributor, say so" if nxt.suggested_qty < nxt.last_qty else "") + ")")
        if done:
            note += "; already suggested, never repeat: " + ", ".join(l.label for l in done)
        return note

    def __post_init__(self):
        self.retailer = self.repo.retailers[self.retailer_id]
        self.pref = self.repo.preferences[self.retailer_id]
        self.reco: RetailerReco = self.engine.for_retailer(self.retailer_id)
        self.resolver = ProductResolver(self.repo.products)
        self.history_skus = {h.sku_id for h in self.repo.history_for(self.retailer_id)}

    # ------------------------------------------------------------------ events (UI + trace)
    def emit(self, kind: str, **data) -> None:
        ev = {"type": kind, "t": datetime.now(config.IST).isoformat(timespec="milliseconds"), **data}
        self.events.append(ev)
        if self.on_event:
            try:
                self.on_event(ev)
            except Exception:
                pass

    def _cart_view(self) -> dict:
        lines = [
            {"sku_id": l.sku_id, "product": l.label, "qty": l.qty, "unit": l.unit,
             "unit_price": l.unit_price, "value": l.value, "source": l.source}
            for l in self.cart.values()
        ]
        return {"lines": lines, "total_value": round(sum(l["value"] for l in lines), 2),
                "cart_version": self.cart_version}

    def _gate(self) -> dict | None:
        if self.ended:
            return {"status": "error", "message": "Call already ended."}
        if self.verified is not True:
            return {"status": "error",
                    "message": "Identity not verified. Confirm you are speaking to the right shop first (verify_identity)."}
        return None

    def _available(self, sku_id: str) -> int:
        stock = self.repo.stock[(self.retailer.distributor_id, sku_id)].stock
        return max(0, stock - self.repo.reserved_by_others(self.retailer.distributor_id, sku_id, self.call_id))

    def _product_info(self, sku_id: str) -> dict:
        p = self.repo.products[sku_id]
        avail = self._available(sku_id)
        h = self.repo.history_line(self.retailer_id, sku_id)
        info = {
            "sku_id": sku_id, "product": p.label, "brand": p.brand, "selling_unit": p.selling_unit,
            "price_inr": p.price, "mrp_inr": p.mrp, "available_units": avail,
            "stock_status": "out_of_stock" if avail <= 0 else ("low" if avail <= 15 else "available"),
        }
        if h:
            info["last_ordered_qty"] = h.last_qty
            info["days_since_last_order"] = h.days_since
        if avail <= 0:
            alt = self.engine.alternative_for(self.retailer_id, sku_id)
            if alt:
                info["in_stock_alternative"] = {"sku_id": alt, "product": self.repo.products[alt].label,
                                                "price_inr": self.repo.products[alt].price,
                                                "available_units": self._available(alt)}
        return info

    # ================================================================== TOOLS
    def verify_identity(self, is_right_party: bool, speaker_name: str | None = None) -> dict:
        if self.ended:
            return {"status": "error", "message": "Call already ended."}
        if is_right_party and self._live() and not self.identity_reasked and not self._identity_said():
            # "Hello" is not "yes, this is the shop" (test calls 10 Dec): ask once more before revealing anything
            self.identity_reasked = True
            self.emit("decision", decision="identity_unconfirmed", reason="no yes or shop name in the reply",
                      reply=self.last_retailer_text)
            return {"status": "not_confirmed",
                    "message": f"They have not confirmed this is {self.retailer.name}. Share nothing yet: politely "
                               f"ask once more whether this is {self.retailer.name}."}
        self.verified = bool(is_right_party)
        self.emit("identity", verified=self.verified, speaker=speaker_name)
        if not self.verified:
            self.disposition = "WRONG_PARTY"
            return {"status": "wrong_party",
                    "instruction": "Apologise for the trouble and end the call politely (end_call WRONG_PARTY). "
                                   "Do not mention any order, product or purchase details."}
        from gtagent.reco.brief import render_brief
        callback = self.repo.open_callback(self.retailer_id)
        return {"status": "verified", "retailer_brief": render_brief(self, callback)}

    def _identity_said(self) -> bool:
        last = self.last_retailer_text or ""
        if re.fullmatch(r"\W*(ji|जी|हाँ जी|हां जी)\W*", last.strip().lower()):
            return True
        if _has_any(last, IDENTITY_YES):
            return True
        shop = [w for w in _norm(self.retailer.name).split() if len(w) > 3 and w not in ("store", "stores", "general")]
        return any(w in _norm(last) for w in shop)

    def find_product(self, query: str) -> dict:
        if (g := self._gate()):
            return g
        res = self.resolver.resolve(query, self.history_skus)
        out: dict = {"status": res.status, "note": res.note}
        if res.sku_id:
            out["product"] = self._product_info(res.sku_id)
        if res.candidates:
            out["candidates"] = [
                {**self._product_info(s), "previously_bought": s in self.history_skus} for s in res.candidates[:5]
            ]
        self.emit("tool_find_product", query=query, result=out["status"],
                  skus=[res.sku_id] if res.sku_id else (res.candidates or []))
        return out

    def set_order_line(self, sku_id: str | None = None, quantity=None, unit: str = "piece", source: str = "requested",
                       confirmed_unusual_quantity: bool = False, product: str | None = None) -> dict:
        if (g := self._gate()):
            return g
        if quantity is None:
            return {"status": "error", "message": "Give the quantity. Not added."}
        sku_id = (sku_id or "").upper()
        if sku_id not in self.repo.products and product:
            # one step per item: a 4-item order took 8 tool rounds and dropped the last item (test call 10 Dec)
            found = self.find_product(product)
            if found.get("status") != "resolved" or "product" not in found:
                return {**found, "status": found.get("status") if found.get("status") != "resolved" else "unclear",
                        "message": "Not added. Ask the retailer which product / pack size they mean."}
            sku_id = found["product"]["sku_id"]
        if sku_id not in self.repo.products:
            return {"status": "error", "message": f"Unknown product '{sku_id or product}'. Not added."}
        p = self.repo.products[sku_id]
        if source == "requested" and self._live() and p.brand.lower() not in self.heard_brands:
            # not named by the retailer: at best they agreed to our pitch -> judge (and record) it as a suggestion
            c = self.reco.cross_sell
            source = "cross_sell" if c and c.sku_id == sku_id else "suggested"
        if (g := self._provenance(p, source)):
            return g
        if (g := self._variant_said(p, source)) or (g := self._size_said(p, source)):
            return g
        q = to_selling_units(quantity, unit, p)
        if q.status != "ok":
            self.emit("decision", decision="clarify_quantity", sku_id=sku_id, product=p.label,
                      reason=q.note, quantity=quantity, unit=unit)
            return {"status": q.status, "message": q.note}
        units = q.units
        if (g := self._qty_said(p, quantity, units, source)):
            return g
        avail = self._available(sku_id)
        if avail <= 0:
            info = self._product_info(sku_id)
            self.emit("decision", decision="blocked_out_of_stock", sku_id=sku_id, product=p.label,
                      reason=f"distributor {self.retailer.distributor_id} has 0 available",
                      alternative=info.get("in_stock_alternative"))
            return {"status": "out_of_stock", "message": f"{p.label} is out of stock at the distributor. Not added.",
                    "in_stock_alternative": info.get("in_stock_alternative")}
        if units > avail:
            self.emit("decision", decision="blocked_exceeds_stock", sku_id=sku_id, product=p.label,
                      reason=f"requested {units} > available {avail}")
            self.offered_units[sku_id] = avail
            return {"status": "exceeds_stock", "requested_units": units, "available_units": avail,
                    "message": f"Only {avail} available. Not changed. Ask whether to take {avail} now "
                               f"(rest can be followed up) or revise."}
        h = self.repo.history_line(self.retailer_id, sku_id)
        hist_max = max(h.last_qty, h.prev_qty, h.avg_monthly_qty) if h else 0
        unusual = (h and units > config.ANOMALY_QTY_MULTIPLE * hist_max) or (not h and units > 50)
        if self.offered_units.get(sku_id) == units:
            unusual = False   # they asked for more and accepted our stock cap: no mishearing risk
        if unusual and confirmed_unusual_quantity and self._live() \
                and self.unusual_asked.get(sku_id, self.retailer_turn) >= self.retailer_turn:
            self.unusual_asked.setdefault(sku_id, self.retailer_turn)
            self.emit("decision", decision="confirm_blocked", reason="unusual qty confirmed before retailer replied")
            return {"status": "awaiting_reply",
                    "message": "You asked the retailer to confirm this quantity. Wait for their answer."}
        if unusual and not confirmed_unusual_quantity:
            self.unusual_asked.setdefault(sku_id, self.retailer_turn)
            self.emit("decision", decision="confirm_unusual_qty", sku_id=sku_id, product=p.label,
                      reason=f"{units} vs historical max {hist_max:g}")
            return {"status": "confirm_unusual_quantity", "requested_units": units,
                    "historical_max": hist_max,
                    "message": "Quantity is unusually high vs this shop's history (possible mishearing). "
                               "Repeat the number to the retailer and WAIT for their answer; only after they confirm, "
                               "call again with confirmed_unusual_quantity=true."}
        if units < p.moq:
            return {"status": "below_moq", "message": f"Minimum order is {p.moq}."}

        prev = self.cart.get(sku_id)
        self.cart[sku_id] = CartLine(sku_id, p.label, units, p.selling_unit, p.price,
                                     prev.source if prev and source == "requested" else source)
        self.cart_version += 1
        self.repo.hold(self.call_id, self.retailer.distributor_id, sku_id, units)
        view = self._cart_view()
        out = {"status": "ok", "line": {"product": p.label, "qty": units, "unit": p.selling_unit,
                                        "value": round(units * p.price, 2)},
               "cart": view, "note": "Cart changed: a full read-back is required before confirming."}
        if q.note:
            out["conversion_note"] = q.note
        if view["total_value"] > self.reco.order_value_ceiling:
            out["warning"] = (f"Order value ₹{view['total_value']:.0f} is unusually high for this shop "
                              f"(typical ₹{self.pref.typical_order_value:.0f}); double-check quantities in read-back.")
        self.emit("cart", action="set", sku_id=sku_id, product=p.label, qty=units,
                  previous_qty=prev.qty if prev else None, source=self.cart[sku_id].source, cart=view,
                  reason=self._reason_for(sku_id, units))
        return out

    def _reason_for(self, sku_id: str, units: int) -> str:
        line = next((l for l in self.reco.lines if l.sku_id == sku_id), None)
        if line:
            return f"suggested {line.suggested_qty} ({line.reason})"
        if self.reco.cross_sell and self.reco.cross_sell.sku_id == sku_id:
            return f"cross-sell: {self.reco.cross_sell.reason}"
        return "retailer request (no purchase history for this SKU)"

    def remove_order_line(self, sku_id: str) -> dict:
        if (g := self._gate()):
            return g
        sku_id = (sku_id or "").upper()
        if sku_id not in self.cart:
            return {"status": "error", "message": "That product is not in the order.", "cart": self._cart_view()}
        line = self.cart.pop(sku_id)
        self.cart_version += 1
        self.repo.release(self.call_id, sku_id)
        view = self._cart_view()
        self.emit("cart", action="remove", sku_id=sku_id, product=line.label, cart=view)
        return {"status": "ok", "removed": line.label, "cart": view,
                "note": "Cart changed: a full read-back is required before confirming."}

    def read_back_order(self) -> dict:
        if (g := self._gate()):
            return g
        view = self._cart_view()
        if not view["lines"]:
            return {"status": "empty", "message": "No items in the order yet."}
        if (g := self._cross_sell_moment()):
            return g
        self.readback_version = self.cart_version
        self.readback_turn = self.retailer_turn
        self.emit("readback", cart=view)
        return {"status": "ok", **view,
                "instruction": "The system reads this order (every line and the total) to the retailer word for "
                               "word and asks if it is correct. Don't read it yourself. Their clear yes places it; "
                               "if they change something, update it and call read_back_order again."}

    def confirm_order(self, retailer_reply: str) -> dict:
        if (g := self._gate()):
            return g
        if not self.cart:
            return {"status": "error", "message": "Order is empty."}
        if self.readback_version != self.cart_version:
            self.emit("decision", decision="confirm_blocked", reason="cart changed since last read-back")
            return {"status": "readback_required",
                    "message": "The order changed after the last read-back (or was never read back). "
                               "Call read_back_order and read the full updated order first."}
        if self._live():
            if self.readback_turn == self.retailer_turn:
                self.emit("decision", decision="confirm_blocked", reason="no retailer reply since read-back")
                return {"status": "awaiting_reply",
                        "message": "You just read the order back. Stop and wait for the retailer's answer."}
            retailer_reply = self.last_retailer_text   # judge what they actually said, not a paraphrase
        verdict = classify_confirmation(retailer_reply)
        if verdict != "yes":
            self.emit("decision", decision="confirm_blocked", reason=f"reply not an explicit yes ({verdict})",
                      reply=retailer_reply)
            return {"status": "not_confirmed", "verdict": verdict,
                    "message": "The reply is not an explicit confirmation. Ask clearly whether to place the order, "
                               "or what to change."}
        view = self._cart_view()
        if self.order and self.order.get("cart_version") == self.cart_version:
            return {"status": "already_placed", "order_id": self.order["order_id"]}
        self.order_revision += 1
        now = datetime.now(config.IST).isoformat(timespec="seconds")
        order_id = self.order["order_id"] if self.order else f"ORD-{self.retailer_id}-{uuid.uuid4().hex[:6].upper()}"
        record = {
            "order_id": order_id,
            "revision": self.order_revision,
            "idempotency_key": f"{self.call_id}:{self.cart_version}",
            "call_id": self.call_id,
            "channel": "ai_telecall",
            "retailer_id": self.retailer_id,
            "retailer_name": self.retailer.name,
            "distributor_id": self.retailer.distributor_id,
            "business_date": config.BUSINESS_DATE.isoformat(),
            "lines": [
                {"sku_id": l["sku_id"], "product": l["product"],
                 "pack_size": self.repo.products[l["sku_id"]].pack_size,
                 "qty_units": l["qty"], "selling_unit": l["unit"], "unit_price_inr": l["unit_price"],
                 "line_value_inr": l["value"], "source": l["source"],
                 "stock_at_capture": self.repo.stock[(self.retailer.distributor_id, l["sku_id"])].stock}
                for l in view["lines"]
            ],
            "order_value_inr": view["total_value"],
            "currency": "INR",
            "price_basis": "distributor_billing_price",
            "status": "CONFIRMED",
            "confirmation": {"status": "explicit_yes", "retailer_utterance": retailer_reply,
                             "cart_version": self.cart_version, "confirmed_at": now},
            "created_at": now,
            "cart_version": self.cart_version,
        }
        self.repo.save_order(record)
        self.repo.commit_reservations(self.call_id)
        self._push_to_dms(record)
        self.order = record
        self.disposition = "ORDER_PLACED"
        self.emit("order", order=record)
        return {"status": "placed", "order_id": order_id, "order_value_inr": view["total_value"],
                "instruction": "Thank the retailer, mention the order is placed with their distributor, and close."}

    def _push_to_dms(self, record: dict) -> None:
        """Mock distributor-DMS integration: outbox file per order (idempotency key in the name)."""
        outbox = config.RUNS_DIR / "dms_outbox"
        outbox.mkdir(parents=True, exist_ok=True)
        fname = f"{record['order_id']}_r{record['revision']}.json"
        (outbox / fname).write_text(json.dumps(record, ensure_ascii=False, indent=2))

    def schedule_callback(self, day: str, time_hhmm: str, note: str = "") -> dict:
        if self.ended:
            return {"status": "error", "message": "Call already ended."}
        base = config.BUSINESS_DATE
        d = (day or "today").strip().lower()
        if d in ("today", "aaj"):
            target = base
        elif d in ("tomorrow", "kal"):
            target = base + timedelta(days=1)
        else:
            try:
                target = datetime.fromisoformat(d).date()
            except ValueError:
                return {"status": "error", "message": "day must be today, tomorrow or YYYY-MM-DD"}
        try:
            hh, mm = [int(x) for x in time_hhmm.split(":")[:2]]
            t = time(hh, mm)
        except Exception:
            return {"status": "error", "message": "time_hhmm must be HH:MM (24h)"}
        lo, hi = config.CALLING_HOURS
        if self.clock_hhmm and target == base:
            nh, nm = [int(x) for x in self.clock_hhmm.split(":")]
            if hh * 60 + mm < nh * 60 + nm + 30:
                return {"status": "error", "message": f"It is {self.clock_hhmm} now; a callback must be at least "
                                                      "30 minutes later. Ask the retailer for a time."}
        adjusted = False
        if t < lo:
            t, adjusted = lo, True
        if t > hi:
            target, t, adjusted = target + timedelta(days=1), lo, True
        due = datetime.combine(target, t, tzinfo=config.IST)
        task = self._task("callback", due_at=due.isoformat(), note=note,
                          preferred_window=self.pref.calling_window)
        self.disposition = self.disposition or "CALLBACK"
        return {"status": "scheduled", "callback_at": due.strftime("%d %b %H:%M"), "adjusted_to_calling_hours": adjusted,
                "task_id": task["task_id"]}

    def record_issue(self, issue_type: str, details: str, wants_human_callback: bool = False) -> dict:
        if self.ended:
            return {"status": "error", "message": "Call already ended."}
        it = (issue_type or "").lower()
        if it == "escalation" and self.COMPLAINT_RX.search(" ".join(self.recent_retailer)):
            # a callback about a bad delivery is a complaint ticket (routed to distributor/logistics), not just
            # "wants a human": keeps complaint KPIs honest
            it, wants_human_callback = "complaint", True
        if it not in ("complaint", "escalation", "market_insight", "discount_request"):
            return {"status": "error", "message": "issue_type must be complaint|escalation|market_insight|discount_request"}
        if (g := self._issue_raised(it)):
            return g
        dup = next((t for t in self.tasks if t.get("subtype") == it), None)
        if dup and it != "escalation":
            return {"status": "recorded", "ticket_id": dup["task_id"], "message": "Already noted earlier in this call."}
        task_type = "market_insight" if it in ("market_insight", "discount_request") else it
        task = self._task(task_type, subtype=it, details=details, wants_human_callback=bool(wants_human_callback),
                          route_to=f"{self.retailer.distributor_id} sales rep / ASM")
        if it == "escalation" or wants_human_callback:
            self.disposition = "ESCALATED" if not self.order else self.disposition
        elif it == "complaint" and not self.order:
            self.disposition = self.disposition or "COMPLAINT"
        msg = {"complaint": "Complaint ticket created; sales team will follow up.",
               "escalation": "Escalated to a human sales representative; they will call back.",
               "market_insight": "Insight logged for the sales team.",
               "discount_request": "Discount request noted for the sales team. Do NOT promise anything."}[it]
        return {"status": "recorded", "ticket_id": task["task_id"], "message": msg}

    def _issue_raised(self, it: str) -> dict | None:
        """Complaint / discount tickets go to the sales team: only file them if the retailer's own words raise one
        (the LLM otherwise logs order notes as complaints). Fail-open for regional scripts we don't parse."""
        rxs = {"complaint": [self.COMPLAINT_RX], "discount_request": [self.DISCOUNT_RX],
               "market_insight": [self.MARKET_RX, self.DISCOUNT_RX, self.COMPLAINT_RX]}.get(it)
        heard = " ".join(self.recent_retailer)
        if rxs is None or not self._live() or any(rx.search(heard) for rx in rxs) or re.search(r"[\u0980-\u0DFF]", heard):
            return None
        what = {"complaint": "a complaint", "discount_request": "a discount or scheme",
                "market_insight": "any market or competitor information"}[it]
        if it == "complaint":
            self.emit("decision", decision="blocked_issue", issue_type=it, reason="no complaint words yet: asked to describe")
            return {"status": "not_raised", "message": "Their words don't show a complaint yet. If they are unhappy "
                    "about a past order or service, ask what went wrong, then file it with their description."}
        self.emit("decision", decision="blocked_issue", issue_type=it,
                  reason=f"retailer didn't raise {what}: no ticket filed")
        return {"status": "not_raised",
                "message": f"The retailer did not raise {what} in their own words. Don't file it; "
                           "continue the conversation from where it was."}

    def set_do_not_call(self, reason: str = "") -> dict:
        heard = " ".join(self.recent_retailer)
        if self._live() and not self.DNC_RX.search(heard) and not re.search(r"[\u0980-\u0DFF]", heard):
            # never called again = a lost customer: only on their own words (harness 9 Dec: a complaint became DNC)
            self.emit("decision", decision="blocked_dnc", reason="retailer didn't ask not to be called")
            return {"status": "not_raised", "message": "The retailer did not ask never to be called again. Don't set "
                    "do-not-call. If they only can't talk now, offer a callback."}
        self.repo.add_dnc(self.retailer_id, self.call_id, reason)
        self.disposition = "DNC"
        self.emit("dnc", reason=reason)
        return {"status": "recorded", "instruction": "Apologise, confirm they will not be called again, end the call."}

    def _cross_sell_moment(self) -> dict | None:
        """Business rule, decided in code: offer the ONE cross-sell exactly once, after the retailer's own items
        and before the read-back, never after a complaint or escalation. It is a different kind of offer from the
        due-item suggestions, so it is still made once after they decline one of those (user decision 9 Dec)."""
        c = self.reco.cross_sell
        if (not self._live() or self.cross_sell_offered or not c or c.sku_id in self.cart
                or any(t["type"] in ("complaint", "escalation") for t in self.tasks)):
            return None
        self.cross_sell_offered = True
        if READBACK_ASK_RX.search(self.last_retailer_text or ""):
            # "repeat karo" -> the retailer asked for the order, not a pitch (test call 10 Dec)
            self.emit("decision", decision="cross_sell_skipped", reason="retailer asked to hear / place the order")
            return None
        p = self.repo.products[c.sku_id]
        self.emit("decision", decision="cross_sell_moment", sku_id=c.sku_id, product=c.label, reason=c.reason)
        return {"status": "offer_cross_sell_first", "product": c.label, "price_inr": p.price,
                "trial_qty": c.trial_qty, "reason": say_reason(c.reason, self.reply_lang),
                "message": "Before the read-back, offer this ONCE in one short sentence with its reason (keep the "
                           "reason's numbers exactly as given). It is a "
                           "normal paid order of the trial quantity: never call it free. If they decline, accept at "
                           "once; then call read_back_order."}

    def _qty_said(self, p, quantity, units: int, source: str) -> dict | None:
        """The quantity must be one the retailer said (last 3 utterances; products allowed for "2 box ... 24 per
        box"), or our suggestion they just said yes to. Stops the LLM swapping in its own suggested number.
        Fail-open when no number is recognisable (e.g. regional number words): the read-back is the net."""
        if not self._live() or (p.sku_id in self.cart and self.cart[p.sku_id].qty == units):
            return None
        last = self.last_retailer_text or ""
        if (g := self._box_as_pieces(p, quantity)):
            return g
        if not spoken_numbers(last, include_pack_sizes=False) and re.search(r"[\u0980-\u0DFF]", last):
            return None   # regional-script reply: we don't parse those number words yet -> read-back is the net
        said = set().union(*(spoken_numbers(t) for t in self.recent_retailer)) if self.recent_retailer else set()
        if not said:
            return None
        said |= {a * b for a in said for b in said}
        try:
            q = float(quantity)
        except (TypeError, ValueError):
            q = None
        if q in said or float(units) in said:
            return None
        if (classify_confirmation(last.lower()) == "yes"
                and (q in spoken_numbers(self.replied_to) or float(units) in spoken_numbers(self.replied_to))):
            return None   # "haan" to a number we just proposed (suggestion or stock-capped offer)
        self.emit("decision", decision="blocked_unsaid_qty", sku_id=p.sku_id, product=p.label,
                  reason=f"{quantity} not among numbers the retailer said {sorted(said)[:6]}")
        return {"status": "quantity_not_said",
                "message": f"The retailer did not say {quantity}. Use exactly the number they said. If you want to "
                           "suggest a different quantity, ask them first and wait for their answer."}

    _UNIT_RX = r"(ml|mili|मिली|एमएल|ltr|litre|liter|lit|l|लीटर|kg|kilo|किलो|gm|gram|grams|g|ग्राम)"
    _BIG_UNITS = {"ltr", "litre", "liter", "lit", "l", "लीटर", "kg", "kilo", "किलो"}

    @classmethod
    def _base_size(cls, pack_size: str) -> float:
        n, u = pack_size.split()[0], pack_size.split()[-1].lower()
        return float(n) * (1000 if u in cls._BIG_UNITS else 1)

    def _sizes_mentioned(self, texts: list[str], line_sizes: set[float]) -> set[float]:
        """Pack sizes (in ml/g) in these texts: '500 ml', '1 L', 'ek litre', 'आधा लीटर', or a bare '500' that is
        one of this product's sizes (bare numbers under 10 are quantities, not sizes)."""
        out: set[float] = set()
        word = r"[\w\u0900-\u097F.]+"
        for t in texts:
            tl = (t or "").lower()
            for m in re.finditer(rf"(\d+(?:\.\d+)?)\s*{self._UNIT_RX}(?![\w\u0900-\u097F])", tl):
                out.add(float(m.group(1)) * (1000 if m.group(2) in self._BIG_UNITS else 1))
            for m in re.finditer(rf"({word})\s+{self._UNIT_RX}(?![\w\u0900-\u097F])", tl):
                w = m.group(1)
                n = 0.5 if w in ("aadha", "adha", "half", "आधा") else spoken_numbers(w) and min(spoken_numbers(w))
                if n:
                    out.add(n * (1000 if m.group(2) in self._BIG_UNITS else 1))
            out |= {n for n in spoken_numbers(tl, include_pack_sizes=False) if n >= 10 and n in line_sizes}
        return out

    DEFAULT_LINE = {"Parachute": "Parachute Coconut Oil"}   # plain "Parachute" = coconut oil (as the resolver)

    def _variant_said(self, p, source: str) -> dict | None:
        """The retailer's words must pick this product line, not just the brand: "Parachute 200 ml" is coconut oil,
        never Advansed Aloe Vera (harness 9 Dec). Same rule as pack size: they say it, or we ask."""
        if source != "requested" or not self._live() or p.sku_id in self.cart:
            return None
        names = sorted({q.product_name for q in self.repo.products.values() if q.brand == p.brand})
        if len(names) < 2:
            return None
        heard = " ".join(self.recent_retailer)
        if re.search(r"[\u0980-\u0DFF]", self.last_retailer_text or "") or any(w in heard.lower() for w in self.REPEAT_WORDS):
            return None
        lines = {n: self.resolver._lines_of(_norm(n)) for n in names}
        mine = lines[p.product_name]
        shared = set().union(*(v for n, v in lines.items() if n != p.product_name))
        distinct = (mine - shared) or mine
        said = set().union(*(self.resolver._lines_of(_norm(t)) for t in self.recent_retailer + [self.replied_to]))
        others_said = said & set().union(*(((v - mine) or v) for n, v in lines.items() if n != p.product_name))
        if distinct & said or (self.DEFAULT_LINE.get(p.brand) == p.product_name and not others_said):
            return None
        brand_skus = [q for q in self.repo.products.values() if q.brand == p.brand]
        sizes = self._sizes_mentioned(self.recent_retailer + [self.replied_to], {self._base_size(q.pack_size) for q in brand_skus})
        fits = {q.product_name for q in brand_skus if self._base_size(q.pack_size) in sizes}
        if fits == {p.product_name}:
            return None   # "Saffola 5 litre": only Saffola Gold comes in 5 L
        options = [n for n in names if (not fits or n in fits) and any(
            self._available(q.sku_id) > 0 for q in brand_skus if q.product_name == n)]
        self.emit("decision", decision="variant_not_said", sku_id=p.sku_id, product=p.label,
                  reason=f"retailer said {p.brand}, not which one; options {', '.join(options)}")
        return {"status": "variant_not_said", "options": options,
                "message": f"The retailer said {p.brand} but not which product. Ask which one ({', '.join(options)}); "
                           "don't pick one yourself."}

    def _size_said(self, p, source: str) -> dict | None:
        """A product the retailer names must be in a pack size they said (or picked from sizes we offered).
        Stops the LLM choosing "Parachute 500 ml" when the retailer only said "Parachute"."""
        if source != "requested" or not self._live() or p.sku_id in self.cart:
            return None
        line = [q for q in self.repo.products.values() if q.product_name == p.product_name]
        if len(line) < 2:
            return None
        last = self.last_retailer_text or ""
        heard = " ".join(self.recent_retailer)
        if re.search(r"[\u0980-\u0DFF]", last) or any(w in heard.lower() for w in self.REPEAT_WORDS):
            return None   # regional script we don't parse, or "same as last time": the read-back is the net
        mine = self._base_size(p.pack_size)
        said = self._sizes_mentioned(self.recent_retailer + [self.replied_to], {self._base_size(q.pack_size) for q in line})
        if mine in said or (not said and self.SIZE_WORDS_RX.search(heard.lower())):
            return None   # said it, picked it from our options, or "chhota/bada wala" (we don't map those)
        options = [q.pack_size for q in sorted(line, key=lambda q: self._base_size(q.pack_size)) if self._available(q.sku_id) > 0]
        self.emit("decision", decision="pack_size_not_said", sku_id=p.sku_id, product=p.label,
                  reason=f"retailer didn't say {p.pack_size}; options {', '.join(options)}")
        return {"status": "pack_size_not_said", "pack_sizes_in_stock": options,
                "message": f"The retailer did not say which pack size of {p.product_name}. Ask them "
                           f"({' or '.join(options)}); don't pick one yourself."}

    def _box_as_pieces(self, p, quantity) -> dict | None:
        """Retailer said "2 box Parachute" and the LLM set 2 pieces: never accept a case count as pieces."""
        try:
            q = float(quantity)
        except (TypeError, ValueError):
            return None
        for t in self.recent_retailer:
            tl = t.lower()
            if p.brand.lower() not in self.resolver._brand_of(_norm(tl)):
                continue
            for tok, word in re.findall(r"([\w\u0900-\u097F.]+)\s+([\w\u0900-\u097F]+)", tl):
                if word in CASE_WORDS and q in spoken_numbers(tok):
                    self.emit("decision", decision="clarify_quantity", sku_id=p.sku_id, product=p.label,
                              reason=f"retailer said '{tok} {word}'; {quantity} is a case count, not pieces")
                    return {"status": "needs_clarification",
                            "message": f"The retailer said {tok} {word}, not {quantity} pieces. Ask how many pieces "
                                       f"are in one {word}, then set the total pieces."}
        return None

    REPEAT_WORDS = ("pichhli", "pichli", "last time", "same", "wahi", "vahi", "jaisa", "purana",
                    "पिछली", "वही", "जैसा", "पुराना")

    def _provenance(self, p, source: str) -> dict | None:
        """Every cart line must trace to the retailer: they named the brand (requested) or just agreed to the
        agent's suggestion (suggested). Stops the LLM adding brief items nobody asked for."""
        if not self._live():
            return None
        last = (self.last_retailer_text or "").lower()
        if source == "requested" and p.brand.lower() in self.heard_brands:
            return None
        pitched = p.brand.lower() in self.replied_to.lower()
        verdict = classify_confirmation(last)
        if source != "requested" and (p.brand.lower() in last or any(w in last for w in self.REPEAT_WORDS)
                                      or (pitched and (verdict == "yes" or (verdict != "no" and spoken_numbers(last))))):
            return None
        self.emit("decision", decision="blocked_unrequested", sku_id=p.sku_id, product=p.label, source=source,
                  reason="retailer has not named it or said yes to it")
        return {"status": "not_requested",
                "message": "The retailer has not asked for or agreed to this product. Don't add it; if you want to, "
                           "suggest it and wait for their yes (then use source='suggested')."}

    def end_call(self, disposition: str | None = None, summary: str = "") -> dict:
        if self.ended:
            return {"status": "already_ended"}
        if (disposition or "").upper() == "ORDER_PLACED" and not self.order:
            if self.cart:
                self.emit("decision", decision="end_blocked", reason="ORDER_PLACED claimed but nothing confirmed")
                return {"status": "error", "message": "No order has been placed. If the retailer said yes to the "
                        "read-back, call confirm_order now; otherwise end with NO_ORDER."}
            disposition = "NO_ORDER"
        if not self.order:
            self.repo.release(self.call_id)
        final = self.disposition or (disposition or "NO_ORDER").upper()
        if self.order:
            final = "ORDER_PLACED"
        self.disposition = final
        self.ended = True
        self.emit("call_end", disposition=final, summary=summary)
        return {"status": "ended", "disposition": final}

    def _task(self, kind: str, **payload) -> dict:
        task = {"task_id": f"T-{kind[:3].upper()}-{uuid.uuid4().hex[:6].upper()}", "call_id": self.call_id,
                "retailer_id": self.retailer_id, "retailer_name": self.retailer.name, "type": kind, "status": "open",
                "created_at": datetime.now(config.IST).isoformat(timespec="seconds"), **payload}
        self.repo.save_task(task)
        self.tasks.append(task)
        self.emit("task", task=task)
        return task

    # ------------------------------------------------------------------ dispatch
    def call_tool(self, name: str, args: dict) -> dict:
        fn = getattr(self, name, None)
        if name not in TOOL_NAMES or fn is None:
            return {"status": "error", "message": f"Unknown tool {name}"}
        try:
            result = fn(**(args or {}))
        except TypeError as e:
            result = {"status": "error", "message": f"Bad arguments: {e}"}
        self.emit("tool", name=name, args=args, result=result)
        return result


TOOL_NAMES = {
    "verify_identity", "find_product", "set_order_line", "remove_order_line", "read_back_order", "confirm_order",
    "schedule_callback", "record_issue", "set_do_not_call", "end_call",
}
