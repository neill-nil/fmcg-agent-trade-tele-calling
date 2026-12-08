"""Quantity / unit understanding.

Canonical unit = the SKU's selling unit (piece / pack / sachet). Rules:
* piece-like words -> 1:1
* dozen -> 12 (universal convention)
* litre / ml / kg / g -> converted via the SKU pack size, only if it divides exactly
* box / carton / case / peti / crate / ladi / dabba -> NO conversion data in the master,
  so we refuse to guess and ask the retailer (CS07)
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from gtagent.data.repo import Product

PIECE_WORDS = {
    "piece", "pieces", "pc", "pcs", "unit", "units", "nag", "नग", "pack", "packs", "packet", "packets",
    "पैकेट", "bottle", "bottles", "बोतल", "sachet", "sachets", "पीस", "jar", "jars", "tube", "tubes",
    "can", "cans", "pouch", "pouches", "", "1-litre pack", "5-litre pack", "litre pack", "tin", "tins",
}
DOZEN_WORDS = {"dozen", "dozens", "darjan", "darjen", "दर्जन"}
CASE_WORDS = {
    "box", "boxes", "carton", "cartons", "case", "cases", "peti", "petis", "पेटी", "crate", "crates",
    "dabba", "dabbe", "डिब्बा", "डिब्बे", "ladi", "लड़ी", "strip", "strips", "bundle", "bundles", "outer",
    "shipper", "पेटियां", "बॉक्स", "कार्टन",
}
VOLUME_WORDS = {"litre": 1000, "litres": 1000, "liter": 1000, "liters": 1000, "l": 1000, "ltr": 1000,
                "लीटर": 1000, "लिटर": 1000, "ml": 1, "एमएल": 1}
MASS_WORDS = {"kg": 1000, "kilo": 1000, "किलो": 1000, "g": 1, "gm": 1, "gram": 1, "grams": 1, "ग्राम": 1}


@dataclass
class QtyResult:
    status: str                  # ok | needs_clarification | invalid
    units: int | None = None
    note: str = ""


def _to_number(q) -> float | None:
    if isinstance(q, (int, float)):
        return float(q)
    s = str(q).strip().lower()
    if s in ("aadha", "आधा", "half"):
        return 0.5
    try:
        return float(s)
    except ValueError:
        m = re.match(r"^(\d+(?:\.\d+)?)", s)
        return float(m.group(1)) if m else None


def to_selling_units(quantity, unit: str | None, product: Product) -> QtyResult:
    n = _to_number(quantity)
    if n is None:
        return QtyResult("invalid", note="Quantity is not a number; ask the retailer to repeat the quantity.")
    if n <= 0:
        return QtyResult("invalid", note="Quantity must be positive.")
    u = (unit or "").strip().lower()

    if u in CASE_WORDS:
        return QtyResult(
            "needs_clarification",
            note=(f"'{unit}' has no conversion in the product master for {product.label}. "
                  f"Do NOT guess. Ask how many {product.selling_unit}s they want "
                  f"(or how many {product.selling_unit}s are in one {unit})."),
        )
    if u in DOZEN_WORDS:
        n = n * 12
        u = "piece"
    if u in PIECE_WORDS or u == product.selling_unit.lower():
        if n != int(n):
            return QtyResult("needs_clarification", note="Fractional pieces are not possible; confirm a whole number.")
        return QtyResult("ok", units=int(n))

    pack_amt, pack_base = product.pack_quantity
    if u in VOLUME_WORDS or u in MASS_WORDS:
        factor = VOLUME_WORDS.get(u) or MASS_WORDS.get(u)
        base = "ml" if u in VOLUME_WORDS else "g"
        if base != pack_base:
            return QtyResult("invalid", note=f"{product.label} is sold by {pack_base}, not {u}.")
        total = n * factor
        packs = total / pack_amt
        if abs(packs - round(packs)) > 1e-9 or round(packs) == 0:
            return QtyResult(
                "needs_clarification",
                note=f"{n:g} {unit} does not divide into {product.pack_size} packs exactly; confirm number of packs.",
            )
        packs = int(round(packs))
        note = ""
        if pack_amt != factor:  # e.g. "2 litre" of a 500 ml SKU -> 4 bottles; read it back explicitly
            note = f"Converted {n:g} {unit} -> {packs} x {product.pack_size}. Read this conversion back to the retailer."
        return QtyResult("ok", units=packs, note=note)

    return QtyResult(
        "needs_clarification",
        note=f"Unknown unit '{unit}'. Ask the retailer how many {product.selling_unit}s they want.",
    )


# Spoken quantities as STT writes them: digits mostly, number words sometimes (Hindi, Hinglish, English).
_NUM_WORDS = {
    "ek": 1, "one": 1, "teen": 3, "three": 3, "char": 4, "chaar": 4, "four": 4, "paanch": 5, "panch": 5, "five": 5,
    "chhe": 6, "chhah": 6, "che": 6, "six": 6, "saat": 7, "seven": 7, "aath": 8, "eight": 8, "nau": 9, "nine": 9,
    "das": 10, "ten": 10, "gyarah": 11, "eleven": 11, "barah": 12, "baarah": 12, "twelve": 12, "terah": 13,
    "chaudah": 14, "pandrah": 15, "fifteen": 15, "solah": 16, "satrah": 17, "atharah": 18, "unnis": 19,
    "bees": 20, "twenty": 20, "pachees": 25, "pachchis": 25, "tees": 30, "thirty": 30, "chalis": 40, "chaalis": 40,
    "forty": 40, "pachas": 50, "pachaas": 50, "fifty": 50, "sau": 100, "hundred": 100,
    "एक": 1, "तीन": 3, "चार": 4, "पांच": 5, "पाँच": 5, "छह": 6, "छः": 6, "सात": 7, "आठ": 8, "नौ": 9, "दस": 10,
    "ग्यारह": 11, "बारह": 12, "तेरह": 13, "चौदह": 14, "पंद्रह": 15, "सोलह": 16, "सत्रह": 17, "अठारह": 18,
    "उन्नीस": 19, "बीस": 20, "पच्चीस": 25, "तीस": 30, "चालीस": 40, "पचास": 50, "सौ": 100,
}
# "do"/"दो" is also the verb "give" (bhej do) -> only a number when a unit follows it
_DO_NUMBER = re.compile(r"\b(do|दो)\s+(piece|pieces|pc|pcs|पीस|packet|pack|पैकेट|box|dabba|डब्बा|bottle|बोतल|"
                        r"dozen|darjan|दर्जन|kilo|किलो|litre|लीटर)", re.I)


_PACK_RX = re.compile(r"\d+(?:\.\d+)?\s*(ml|l|ltr|litre|liter|g|gm|gram|grams|kg|मिली|लीटर|ग्राम)\b", re.I)


def spoken_numbers(text: str, include_pack_sizes: bool = True) -> set[float]:
    """Every number the retailer said in this text ("200 ml" pack sizes optional)."""
    t = (text or "").lower()
    if not include_pack_sizes:
        t = _PACK_RX.sub(" ", t)
    nums = {float(x.replace(",", "")) for x in re.findall(r"\d[\d,]*(?:\.\d+)?", t)}
    nums |= {float(_NUM_WORDS[w]) for w in re.findall(r"[\w\u0900-\u097F]+", t) if w in _NUM_WORDS}
    if _DO_NUMBER.search(t):
        nums.add(2.0)
    return nums
