"""Language detection + switching policy.

Problem: a typical retailer line ("500 ml ke 15 aur 200 ml ke 10 de dijiye") is Latin-script,
number-heavy and grammatically Hindi, and every Hindi sentence carries English words
("stock", "order", "piece"). Generic detectors flip-flop on this. So we combine:

  1. prior            - preferred language from the master data
  2. STT language id  - optional hint (code + probability) from the speech recogniser
  3. text signals     - Unicode script + romanised-Hindi vs English function-word counts
  4. switching policy - switch only on 2 consecutive turns, or 1 strong turn, or an explicit request.
                        Hinglish is a register of Hindi, not a switch to English.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

LANG_CODES = {
    "Hindi": "hi-IN", "English": "en-IN", "Tamil": "ta-IN", "Telugu": "te-IN", "Kannada": "kn-IN",
    "Malayalam": "ml-IN", "Marathi": "mr-IN", "Gujarati": "gu-IN", "Bengali": "bn-IN", "Odia": "od-IN",
    "Assamese": "as-IN", "Punjabi": "pa-IN",
}
CODE_TO_LANG = {v.split("-")[0]: k for k, v in LANG_CODES.items()}
CODE_TO_LANG["or"] = "Odia"

SCRIPTS = [  # (start, end, language)
    (0x0900, 0x097F, "Hindi"),       # Devanagari (Hindi/Marathi disambiguated below)
    (0x0980, 0x09FF, "Bengali"),     # Bengali/Assamese disambiguated below
    (0x0A00, 0x0A7F, "Punjabi"),
    (0x0A80, 0x0AFF, "Gujarati"),
    (0x0B00, 0x0B7F, "Odia"),
    (0x0B80, 0x0BFF, "Tamil"),
    (0x0C00, 0x0C7F, "Telugu"),
    (0x0C80, 0x0CFF, "Kannada"),
    (0x0D00, 0x0D7F, "Malayalam"),
]
MARATHI_MARKERS = {"आहे", "नाही", "काय", "पाहिजे", "हवे", "हवं", "आणि", "मला", "तुम्ही", "होय", "नको", "आहेत"}
ASSAMESE_CHARS = set("ৰৱ")

HINGLISH = {
    "haan", "han", "haa", "nahi", "nahin", "nai", "hai", "hain", "ho", "ka", "ke", "ki", "ko", "kar", "karo",
    "karna", "kardo", "do", "de", "dena", "dijiye", "dijie", "bhej", "bhejo", "bhejna", "bhai", "ji", "aur",
    "kitna", "kitne", "wala", "wale", "wali", "abhi", "thoda", "chahiye", "mein", "me", "theek", "thik", "accha",
    "acha", "bolo", "boliye", "baad", "kal", "pichhli", "pichli", "baar", "kya", "kyun", "mera", "meri", "hum",
    "aap", "aapka", "tum", "yeh", "ye", "woh", "wo", "jo", "se", "par", "pe", "bas", "sirf", "zyada", "kam",
    "lena", "lenge", "chalega", "rakh", "rakho", "dukaan", "maal", "bhi", "toh", "to", "na", "mat", "ruko",
    "baje", "sham", "subah", "ek", "bees", "pachaas", "pandrah", "dus", "das", "gaya", "gayi", "raha", "rahi",
}
ENGLISH = {
    "the", "is", "are", "am", "was", "please", "can", "could", "you", "i", "we", "want", "need", "send", "and",
    "what", "how", "much", "many", "my", "it", "this", "that", "of", "for", "yes", "no", "not", "don't", "dont",
    "have", "has", "will", "would", "should", "speak", "talk", "call", "later", "later.", "give", "me", "about",
    "with", "your", "our", "there", "here", "just", "only", "also", "more", "less", "sure", "okay", "right",
    "thanks", "thank", "busy", "now", "today", "tomorrow", "evening", "morning", "after", "before", "let",
    "us", "be", "do", "does", "did", "go", "ahead", "add", "remove", "instead", "actually", "last", "time",
}
# words that are neutral in Hinglish speech (domain vocabulary)
NEUTRAL = {"stock", "order", "piece", "pieces", "ml", "litre", "liter", "kg", "box", "boxes", "pack", "packet",
           "bottle", "rate", "price", "scheme", "discount", "ok", "okay", "sir", "madam", "confirm", "cancel",
           "parachute", "saffola", "nihar", "livon", "set", "wet", "oats", "gold", "serum", "gel", "marico",
           "deo", "honey", "cream", "oil", "coconut", "jasmine", "aloe", "vera", "active", "small", "big"}

EXPLICIT = [
    (re.compile(r"\b(in english|english (me|mein|main|please|mai)|speak english|talk in english)\b", re.I), "English"),
    (re.compile(r"(hindi (me|mein|main|mai)|in hindi|हिंदी में|हिन्दी में)", re.I), "Hindi"),
    (re.compile(r"(tamil(la| la| il| mein)|in tamil|தமிழ்ல|தமிழில்)", re.I), "Tamil"),
    (re.compile(r"(telugu (lo|mein)|in telugu|తెలుగులో)", re.I), "Telugu"),
    (re.compile(r"(marathi (madhe|mein|me)|in marathi|मराठीत|मराठी मध्ये)", re.I), "Marathi"),
    (re.compile(r"(kannada(dalli| mein)|in kannada|ಕನ್ನಡದಲ್ಲಿ)", re.I), "Kannada"),
    (re.compile(r"(bangla(y| mein)|in bengali|বাংলায়)", re.I), "Bengali"),
    (re.compile(r"(gujarati(ma| mein)|in gujarati|ગુજરાતીમાં)", re.I), "Gujarati"),
]


@dataclass
class TurnLang:
    language: str | None      # None = neutral / undecidable (numbers, "ok", brand names)
    confidence: float
    signals: dict


def detect_text(text: str, prior: str = "Hindi") -> TurnLang:
    counts: dict[str, int] = {}
    for ch in text:
        cp = ord(ch)
        for lo, hi, lang in SCRIPTS:
            if lo <= cp <= hi:
                counts[lang] = counts.get(lang, 0) + 1
                break
    letters = sum(1 for ch in text if ch.isalpha())
    if counts:
        lang, n = max(counts.items(), key=lambda kv: kv[1])
        if lang == "Hindi" and (prior == "Marathi" or set(text.split()) & MARATHI_MARKERS):
            lang = "Marathi" if (prior == "Marathi" or set(text.split()) & MARATHI_MARKERS) else lang
        if lang == "Bengali" and (prior == "Assamese" or set(text) & ASSAMESE_CHARS):
            lang = "Assamese"
        share = n / max(letters, 1)
        if share >= 0.3:
            words = len(text.split())
            return TurnLang(lang, min(1.0, 0.6 + share / 2),
                            {"script": lang, "script_share": round(share, 2), "content_words": words})

    words = re.findall(r"[a-zA-Z']+", text.lower())
    content = [w for w in words if w not in NEUTRAL]
    hi = sum(1 for w in content if w in HINGLISH)
    en = sum(1 for w in content if w in ENGLISH and w not in HINGLISH)
    # ambiguous tokens ('do', 'me', 'to', 'na') count for both lists; resolve by majority
    sig = {"hinglish_words": hi, "english_words": en, "content_words": len(content)}
    if hi == 0 and en == 0:
        return TurnLang(None, 0.0, sig)
    if hi >= en:
        return TurnLang("Hindi", min(1.0, 0.4 + 0.15 * (hi - en)), sig)
    if en >= 2 and en > hi:
        return TurnLang("English", min(1.0, 0.4 + 0.15 * (en - hi)), sig)
    return TurnLang(None, 0.2, sig)


@dataclass
class LanguageState:
    preferred: str
    current: str = ""
    pending: str | None = None
    history: list[dict] = field(default_factory=list)

    def __post_init__(self):
        self.current = self.current or self.preferred

    @property
    def code(self) -> str:
        return LANG_CODES.get(self.current, "en-IN")

    def update(self, text: str, stt_code: str | None = None, stt_prob: float | None = None) -> tuple[str, bool]:
        """Returns (response_language, switched_now)."""
        for rx, lang in EXPLICIT:
            if rx.search(text):
                return self._switch(lang, "explicit request", text)

        det = detect_text(text, prior=self.preferred)
        lang, conf = det.language, det.confidence
        if stt_code and stt_prob is not None:
            stt_lang = CODE_TO_LANG.get(stt_code.split("-")[0])
            if stt_lang and stt_prob >= 0.8:
                if lang is None:
                    lang, conf = stt_lang, 0.5
                elif stt_lang == lang:
                    conf = min(1.0, conf + 0.2)
        self.history.append({"text": text[:80], "detected": lang, "conf": round(conf, 2), **det.signals})

        if lang is None or lang == self.current:
            self.pending = None
            return self.current, False
        # short replies ("haanji", "ok ji") never switch language on their own: STT often writes
        # them in a neighbouring script (e.g. Gurmukhi for Hindi "हांजी")
        if det.signals.get("content_words", 0) < 3:
            self.pending = None
            return self.current, False
        strong = conf >= 0.85 and det.signals.get("content_words", 0) >= 4
        if strong or self.pending == lang:
            return self._switch(lang, "strong turn" if strong else "2 consecutive turns", text)
        self.pending = lang
        return self.current, False

    def _switch(self, lang: str, why: str, text: str) -> tuple[str, bool]:
        switched = lang != self.current
        self.current = lang
        self.pending = None
        self.history.append({"text": text[:80], "switch_to": lang, "why": why})
        return self.current, switched
