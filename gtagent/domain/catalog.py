"""Product resolver: maps what a retailer says ("parachute chhoti bottle", "सफोला गोल्ड 5 लीटर")
to catalogue SKUs.

Deterministic on purpose: it never guesses. One match -> resolved; several -> candidates the
agent must ask about (CS12); none -> not found + nearest suggestions.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from rapidfuzz import fuzz

from gtagent.data.repo import Product

# Spoken / regional aliases -> canonical tokens. Devanagari + common romanisations.
BRAND_ALIASES = {
    "parachute": ["parachute", "parachut", "parashoot", "parashut", "पैराशूट", "पेराशूट", "पैराशुट"],
    "saffola": ["saffola", "safola", "saffolla", "सफोला", "सफ़ोला", "सफोला"],
    "nihar": ["nihar", "nihaar", "निहार"],
    "livon": ["livon", "liven", "lion serum", "लिवॉन", "लिवोन", "लिवान"],
    "set wet": ["set wet", "setwet", "set-wet", "सेट वेट", "सेटवेट"],
}
LINE_ALIASES = {
    # token -> list of spoken forms
    "coconut oil": ["coconut oil", "coconut", "nariyal", "naariyal", "नारियल", "tel", "तेल", "oil"],
    "jasmine": ["jasmine", "jasmin", "chameli", "चमेली", "जैस्मिन"],
    "aloe vera": ["aloe vera", "aloevera", "aloe", "एलोवेरा", "एलो वेरा"],
    "advansed": ["advansed", "advanced", "एडवांस्ड"],
    "gold": ["gold", "गोल्ड"],
    "active": ["active", "एक्टिव"],
    "masala oats": ["masala oats", "masala", "मसाला"],
    "oats": ["oats", "oat", "ओट्स"],
    "serum": ["serum", "सीरम"],
    "hair gel": ["hair gel", "gel", "जेल"],
    "deodorant": ["deodorant", "deo", "डियो", "डिओ", "deodrant"],
    "hair cream": ["hair cream", "cream", "क्रीम"],
    "honey": ["honey", "shahad", "shehad", "शहद", "हनी"],
    "peanut butter": ["peanut butter", "peanut", "पीनट"],
}
SMALL_WORDS = ["small", "chhota", "chota", "chhoti", "choti", "छोटा", "छोटी", "chhote"]
BIG_WORDS = ["big", "bada", "badi", "bade", "large", "बड़ा", "बड़ी", "बडा", "बडी"]

_NUM_WORDS = {
    "ek": 1, "एक": 1, "one": 1, "do": 2, "दो": 2, "two": 2, "paanch": 5, "panch": 5, "पांच": 5, "पाँच": 5,
    "five": 5, "das": 10, "दस": 10, "sau": 100, "सौ": 100,
}


def _norm(text: str) -> str:
    text = text.lower().replace("ऑ", "ॉ")
    text = re.sub(r"[,.;:!?()\[\]\"']", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def parse_pack_size(text: str) -> tuple[float, str] | None:
    """Extract a pack size from free text -> (amount in ml/g, base unit)."""
    t = _norm(text)
    if any(w in t for w in ["aadha litre", "aadha liter", "half litre", "आधा लीटर", "aadha ltr"]):
        return 500.0, "ml"
    m = re.search(
        r"(\d+(?:\.\d+)?)\s*(ml|एमएल|मिली|l|ltr|litre|liter|लीटर|लिटर|kg|किलो|g|gm|gram|grams|ग्राम)\b", t
    )
    if not m:
        # spoken form: "paanch sau ml", "do sau ml", "ek litre", "paanch litre"
        m2 = re.search(r"(\w+)\s+(sau|सौ)\s*(ml|एमएल)", t)
        if m2 and m2.group(1) in _NUM_WORDS:
            return _NUM_WORDS[m2.group(1)] * 100.0, "ml"
        m3 = re.search(r"(\w+)\s+(litre|liter|ltr|लीटर|लिटर|kilo|किलो|kg)\b", t)
        if m3 and m3.group(1) in _NUM_WORDS:
            n = _NUM_WORDS[m3.group(1)]
            return (n * 1000.0, "g") if m3.group(2) in ("kilo", "किलो", "kg") else (n * 1000.0, "ml")
        return None
    amount = float(m.group(1))
    unit = m.group(2)
    if unit in ("l", "ltr", "litre", "liter", "लीटर", "लिटर"):
        return amount * 1000, "ml"
    if unit in ("kg", "किलो"):
        return amount * 1000, "g"
    if unit in ("ml", "एमएल", "मिली"):
        return amount, "ml"
    return amount, "g"


@dataclass
class Resolution:
    status: str                       # resolved | ambiguous | not_found
    sku_id: str | None = None
    candidates: list[str] | None = None
    note: str = ""


class ProductResolver:
    def __init__(self, products: dict[str, Product]):
        self.products = products

    def _brand_of(self, t: str) -> set[str]:
        hits = set()
        for brand, forms in BRAND_ALIASES.items():
            for f in forms:
                if f in t or (len(f) > 4 and any(fuzz.ratio(f, w) >= 85 for w in t.split())):
                    hits.add(brand)
        return hits

    def _lines_of(self, t: str) -> set[str]:
        return {line for line, forms in LINE_ALIASES.items() if any(re.search(rf"(^|\s){re.escape(f)}($|\s)", t) for f in forms)}

    def resolve(self, query: str, history_skus: set[str] | None = None) -> Resolution:
        t = _norm(query)
        # exact SKU id mention
        m = re.search(r"\bp0\d\d\b", t)
        if m and m.group(0).upper() in self.products:
            return Resolution("resolved", m.group(0).upper())

        brands = self._brand_of(t)
        lines = self._lines_of(t)
        pack = parse_pack_size(t)
        wants_small = any(w in t.split() for w in SMALL_WORDS)
        wants_big = any(w in t.split() for w in BIG_WORDS)

        cands = list(self.products.values())
        if brands:
            cands = [p for p in cands if p.brand.lower() in brands]
        if lines:
            def line_score(p: Product) -> int:
                name = (p.product_name + " " + p.category).lower()
                return sum(1 for ln in lines if ln in name)
            best = max((line_score(p) for p in cands), default=0)
            if best > 0:
                cands = [p for p in cands if line_score(p) == best]
            # "masala oats" must not silently match plain "oats" and vice versa
            if "masala oats" not in lines and "oats" in lines:
                plain = [p for p in cands if "masala" not in p.product_name.lower()]
                cands = plain or cands
            # plain "Parachute coconut oil" should prefer the base variant over Advansed variants
            if "coconut oil" in lines and not ({"jasmine", "aloe vera", "advansed"} & lines):
                base = [p for p in cands if "advansed" not in p.product_name.lower()]
                cands = base or cands
            if "saffola" in brands and "oil" in t and not ({"gold", "active"} & lines):
                cands = [p for p in cands if p.category == "Edible oil"] or cands
        if "parachute" in brands and not lines:
            # trade usage: plain "Parachute 200 ml" means the flagship coconut oil, not an Advansed variant
            cands = [p for p in cands if p.product_name.lower() == "parachute coconut oil"] or cands
        if not brands and not lines:
            # last resort: fuzzy over full labels
            scored = sorted(self.products.values(), key=lambda p: -fuzz.token_set_ratio(t, p.label.lower()))
            top = [p for p in scored if fuzz.token_set_ratio(t, p.label.lower()) >= 70][:3]
            if not top:
                return Resolution("not_found", candidates=[p.sku_id for p in scored[:3]],
                                  note="No catalogue match; ask the retailer which product they mean.")
            cands = top

        if pack:
            sized = [p for p in cands if p.pack_quantity == pack]
            if sized:
                cands = sized
            else:
                avail = sorted({p.pack_size for p in cands})
                return Resolution("not_found", candidates=[p.sku_id for p in cands],
                                  note=f"That pack size does not exist for this product. Available: {', '.join(avail)}.")
        elif (wants_small or wants_big) and len(cands) > 1:
            sizes = sorted({p.pack_quantity[0] for p in cands})
            target = sizes[0] if wants_small else sizes[-1]
            sized = [p for p in cands if p.pack_quantity[0] == target]
            note = "Size word ('small/big') is relative; confirm the exact pack size with the retailer."
            if len(sized) == 1:
                return Resolution("ambiguous", candidates=[sized[0].sku_id], note=note)
            cands = sized

        if len(cands) == 1:
            return Resolution("resolved", cands[0].sku_id)
        if not cands:
            return Resolution("not_found", note="No catalogue match; ask the retailer which product they mean.")
        ids = [p.sku_id for p in cands]
        if history_skus:
            ids.sort(key=lambda s: (s not in history_skus, s))
        return Resolution("ambiguous", candidates=ids,
                          note="Several SKUs match; ask which one (mention pack size). Previously bought ones listed first.")
