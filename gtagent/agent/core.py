"""Agent loop: one brain for text mode, the test harness and the voice pipeline.

respond() is an async generator that yields speakable text segments as soon as they exist,
so a model's "ek second, check karta hoon" is spoken while its tool calls run.
"""
from __future__ import annotations

import json
import re
import time
from datetime import datetime
from typing import AsyncIterator

from gtagent import config
from gtagent.agent.langdetect import SCRIPTS, LanguageState
from gtagent.agent.llm import Router
from gtagent.agent.prompt import TOOLS, greeting, render_readback, system_prompt
from gtagent.domain.session import CallSession

FALLBACK_LINE = {
    "Hindi": "माफ़ कीजिए, एक बार फिर से बोलेंगे?",
    "English": "Sorry, could you say that once more?",
}
CLOSING_LINE = {
    "Hindi": "धन्यवाद जी, आपका दिन शुभ हो!",
    "English": "Thank you, have a good day!",
}
TECH_FAIL_LINE = {
    "Hindi": "माफ़ कीजिए, थोड़ी तकनीकी दिक्कत है। हमारी टीम आपको जल्दी call करेगी।",
    "English": "Sorry, we're having a technical issue. Our team will call you back shortly.",
}


# Agent speech never legitimately contains brackets: strip [tags], unclosed "[END" at the end, <END>.
_TAG_RX = re.compile(r"\[[^\]\n]{0,40}(\]|$)|<[A-Za-z_/ ]{1,20}>")
_INTERNAL_ID_RX = re.compile(r"\b[PDR]\d{3}\b|\bORD-[\w-]+")   # SKU / distributor / retailer codes are not for retailers' ears
# Statuses after which a question can stand on its own (nothing failed that the agent must explain).
_BENIGN = {"ok", "recorded", "scheduled", "verified"}
_NARRATE_TOOLS = {"read_back_order", "confirm_order"}
# tool statuses that are not a refusal the retailer must hear about
_FINE = _BENIGN | {"resolved", "awaiting_reply", "not_requested", "offer_cross_sell_first", "placed",
                   "already_placed", "ended", "empty"}
# "added" said as done (not "जोड़ दूँ?", which is an offer)
_ADDED_RX = re.compile(r"(जोड़|जोड|डाल|लिख|ऐड|add)\s*(कर\s*)?(दिए|दिया|दी|दिये|लिए|लिया|ली)|\badded\b|"
                       r"\b(jod|daal|likh|add kar)\s*(diye|diya|di|liye|liya)\b", re.I)
_TOOL_WORDS = {t["function"]["name"].replace("_", "") for t in TOOLS}
# Business-critical intent the LLM sometimes misses inside a busy first turn -> code flags it explicitly.
_HUMAN_RX = re.compile(r"\b(real|asli)\s+(sales\s*)?(rep|person|insaan|aadmi|banda)|\bhuman\b|insaan se|aadmi se baat|"
                       r"manager se|computer (nahi|se nahi)|\brobot\b|machine se|इंसान|आदमी से|असली", re.I)

_DNC_RX, _NOT_NOW_RX = CallSession.DNC_RX, CallSession.NOT_NOW_RX


def clean_speech(text: str) -> str:
    """Strip control tags / markdown / internal codes the model sometimes emits; this text goes to TTS."""
    text = _TAG_RX.sub("", text)
    text = _INTERNAL_ID_RX.sub("", text)
    text = re.sub(r"(\d)\.00?\b", r"\1", text)   # "₹2112.0" -> "₹2112" (TTS would say "point zero")
    text = re.sub(r"\([^)]*\)", "", text)
    text = re.sub(r"[*_#`]+", "", text)
    text = re.sub(r"[\u200b\u200c\u200d\u2060\ufeff]+", "", text)   # zero-width runs (harness 9 Dec: "Par​​Parachute ​ ​ ​...")
    return re.sub(r"\s+", " ", text).strip()


_SCRIPT_LABEL = {"Marathi": "Hindi", "Assamese": "Bengali"}   # languages sharing a script range


def wrong_language(text: str, lang: str) -> bool:
    """Cheap script check on the agent's reply. LLMs drift back to the call's opening language even when
    told to switch, which is the #1 live-demo scenario, so code verifies it."""
    counts: dict[str, int] = {}
    for ch in text:
        o = ord(ch)
        for lo, hi, label in SCRIPTS:
            if lo <= o <= hi:
                counts[label] = counts.get(label, 0) + 1
                break
    indic = sum(counts.values())
    if lang == "English":
        return indic >= 3
    script = _SCRIPT_LABEL.get(lang, lang)
    latin_words = len(re.findall(r"[A-Za-z]{2,}", text))
    return counts.get(script, 0) == 0 and (indic > 0 or latin_words >= 6)


def is_glitch(text: str) -> bool:
    """Leaked tool names ("confirmorder") or truncated fragments ("Par Parac") must never reach TTS."""
    t = text.strip()
    if not t:
        return False
    if re.sub(r"[^a-z]", "", t.lower()) in _TOOL_WORDS:
        return True
    return len(t) < 20 and len(t.split()) <= 3 and not re.search(r"[.?!।]$", t)


def repeats_turn(text: str, spoken: list[str]) -> bool:
    """True if this draft only repeats what was already said this turn (harness 9 Dec, CS07: the same question
    three times in one turn while the LLM retried a blocked tool). New numbers always count as new content."""
    words = lambda t: [w.strip(".,?!।|–-:;\"'") for w in t.lower().split()]
    toks = [w for w in words(text) if w]
    if len(toks) < 4 or not spoken:
        return False
    prev = " ".join(spoken)
    if set(re.findall(r"\d+", text.replace(",", ""))) - set(re.findall(r"\d+", prev.replace(",", ""))):
        return False
    seen = set(words(prev))
    return sum(w in seen for w in toks) / len(toks) >= 0.75


def looks_like_readback(text: str, view: dict) -> bool:
    """A read-back the model composed itself: a question that states the cart's exact total."""
    if not view["lines"] or "?" not in text:
        return False
    if f"{round(view['total_value'])}" in re.findall(r"\d+", text.replace(",", "")):
        return True
    # or it lists every line of a multi-item cart and asks (test 10 Dec: no total, retailer heard it twice)
    low = " ".join(text.lower().split())
    return len(view["lines"]) >= 2 and all(l["product"].lower() in low for l in view["lines"])


def mentions_order(text: str, view: dict) -> bool:
    """Text that talks about items in the cart (a partial read-back the code's version replaces)."""
    low = text.lower()
    return looks_like_readback(text, view) or any(l["product"].split()[0].lower() in low for l in view["lines"])


def claims_unadded(text: str, view: dict, products) -> bool:
    """"Saffola Oats के 10 piece जोड़ दिए" when Oats is not in the cart (test call 10 Dec: the item was dropped
    and the retailer was told it was added)."""
    if not _ADDED_RX.search(text):
        return False
    low = " ".join(text.lower().split())
    in_cart = {l["product"].lower() for l in view["lines"]}
    names_in_cart = {n for n in (p.product_name.lower() for p in products) if any(c.startswith(n) for c in in_cart)}
    for p in products:
        label, name = p.label.lower(), p.product_name.lower()
        if label in low and label not in in_cart:
            return True
        if name in low and name not in names_in_cart:
            return True
    return False


def cut_after_question(text: str) -> str:
    """One question per turn: anything after the first '?' is a second question or, worse, the model
    inventing the retailer's answer ("...bhej doon? Ji, bataiye? Nahin, bas yahi do.")."""
    i = text.find("?")
    return text[:i + 1] if 0 <= i < len(text.rstrip()) - 1 else text


class Agent:
    def __init__(self, session: CallSession, llm: Router, now_hhmm: str | None = None, max_rounds: int = 10):
        self.s = session
        self.llm = llm
        self.max_rounds = max_rounds
        self.now_hhmm = now_hhmm or datetime.now(config.IST).strftime("%H:%M")
        self.lang = LanguageState(preferred=session.retailer.language)
        session.clock_hhmm = self.now_hhmm
        self.system = system_prompt(session, self.now_hhmm)
        self.messages: list[dict] = []
        self.turn_metrics: list[dict] = []

    # ------------------------------------------------------------------ helpers
    def _log(self, role: str, text: str, **extra) -> None:
        if role == "agent":
            self.s.note_agent(text)   # lets code check a "haan" / "10" against what we actually proposed
        self.s.emit("transcript", role=role, text=text, lang=self.lang.current, **extra)

    def opening(self) -> str:
        text = greeting(self.lang.current, self.s.retailer.name)
        self.messages.append({"role": "assistant", "content": text})
        self._log("agent", text)
        return text

    def _auto_readback(self) -> str | None:
        """The model read the order out without calling read_back_order: run it in code and record it in history
        as a tool exchange, so the retailer's next "haan" counts and the model sees the real result."""
        result = self.s.read_back_order()
        cid = f"auto_rb_{len(self.messages)}"
        self.messages.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": cid, "type": "function", "function": {"name": "read_back_order", "arguments": "{}"}}]})
        self.messages.append({"role": "tool", "tool_call_id": cid, "name": "read_back_order",
                              "content": json.dumps(result, ensure_ascii=False), "_native_gemini": False})
        return result.get("status")

    def _attach_brief(self, result: dict) -> dict:
        """Move the private brief into the system prompt once identity is verified (kept in the
        stable prefix, survives history trimming)."""
        brief = result.pop("retailer_brief", None)
        if brief:
            self.system += "\n\nRETAILER BRIEF (confidential, verified party only)\n" + brief
            result["note"] = "Identity verified. Retailer brief added to your instructions."
        return result

    # ------------------------------------------------------------------ main loop
    async def respond(self, user_text: str, stt_lang: str | None = None,
                      stt_prob: float | None = None) -> AsyncIterator[str]:
        t0 = time.perf_counter()
        rev0 = self.s.order_revision
        auto = self.s.hear(user_text)
        lang, switched = self.lang.update(user_text, stt_lang, stt_prob)
        self._log("retailer", user_text, switched=switched)
        if switched:
            self.s.emit("language_switch", to=lang, history=self.lang.history[-1])
        self.s.reply_lang = lang
        tag = f"[reply_in={lang}]"
        if auto and auto.get("status") == "placed":
            tag += (f" (system: retailer confirmed the read-back; order {auto['order_id']} is PLACED. "
                    "Thank them in one line and call end_call.)")
        if (note := self.s.pitch_note()):
            tag += f" ({note})"
        if CallSession.COMPETITOR_RX.search(user_text) and not any(t["type"] == "market_insight" for t in self.s.tasks):
            tag += " (retailer shared competitor/market info: record_issue(market_insight) with it)"
        if _DNC_RX.search(user_text) and not _NOT_NOW_RX.search(user_text):
            tag += " (retailer asked never to be called again: call set_do_not_call, apologise, end_call)"
        if _HUMAN_RX.search(user_text):
            tag += " (retailer wants a human: call record_issue(escalation, wants_human_callback=true) now)"
        if switched:
            tag += " (retailer switched language: continue the same conversation in this language)"
        self.messages.append({"role": "user", "content": f"{tag} {user_text}"})

        spoke_any = False
        spoken: list[str] = []
        first_audio_s = None
        backends = []
        system = f"{self.system}\n\nREPLY LANGUAGE THIS TURN: {lang} only."   # suffix keeps the cached prefix
        for _ in range(self.max_rounds):
            try:
                res = await self.llm.complete(system, self.messages, TOOLS)
                draft = clean_speech(res.text)
                if draft and (wrong_language(draft, lang) or is_glitch(draft)):
                    self.s.emit("speech_guard", expected=lang, draft=draft[:80])
                    backends.append(f"{res.backend}:{res.latency_s:.2f}s/{res.tokens}t(rejected)")
                    res = await self.llm.complete(system + f" Your last draft was garbled or in the wrong language: "
                                                  f"reply in {lang}, complete sentences.", self.messages, TOOLS)
                    if is_glitch(clean_speech(res.text)):
                        res.text = ""
            except RuntimeError as e:
                self.s.emit("error", message=str(e))
                line = TECH_FAIL_LINE.get(lang, TECH_FAIL_LINE["English"])
                self._log("agent", line)
                yield line
                return
            backends.append(f"{res.backend}:{res.latency_s:.2f}s/{res.tokens}t")
            res.text = cut_after_question(clean_speech(res.text))
            if res.text and repeats_turn(res.text, spoken):
                self.s.emit("speech_guard", reason="repeat in the same turn", draft=res.text[:80])
                res.text = ""
            if res.raw_assistant is not None:   # history must hold what was actually said
                res.raw_assistant["content"] = res.text
            self.messages.append(res.raw_assistant)
            text = res.text
            # Tools run BEFORE any of this reply is spoken (they are local, milliseconds), so the words can be
            # checked against what code actually decided.
            native = res.backend.startswith("gemini")
            ended = False
            floor = text.endswith("?")   # asked a question -> retailer's turn, unless a tool needs explaining
            rb_status = None
            for tc in res.tool_calls:
                if (tc.name == "end_call" and self.s.cart and not self.s.order
                        and (tc.args or {}).get("disposition", "NO_ORDER").upper() in ("NO_ORDER", "ORDER_PLACED")):
                    # hanging up on a live cart (harness 9 Dec: "10 piece chahiye" -> "धन्यवाद, शुभ दिन"). A real
                    # cancellation empties the cart first (remove_order_line), so the decision is visible in the trace
                    self.s.emit("decision", decision="end_blocked", reason="cart has items that were never confirmed")
                    result = {"status": "error", "message": "The order has items that were never confirmed. Read back "
                              "and ask for confirmation. Only if the retailer cancelled: remove_order_line each item, "
                              "then end_call."}
                elif tc.name == "end_call" and text.endswith("?"):
                    # asked the retailer something and hung up in the same breath: the question stands
                    self.s.emit("decision", decision="end_blocked", reason="asked a question in the same reply")
                    result = {"status": "awaiting_reply",
                              "message": "You just asked the retailer a question. Wait for their answer."}
                else:
                    result = self.s.call_tool(tc.name, tc.args)
                st = result.get("status")
                if tc.name == "read_back_order":
                    rb_status = st
                if st not in ("awaiting_reply", "not_requested") and (tc.name in _NARRATE_TOOLS or st not in _BENIGN):
                    floor = False   # awaiting_reply = it confirmed in the same breath; the question stands
                if tc.name == "verify_identity":
                    result = self._attach_brief(result)
                if tc.name == "end_call":
                    ended = self.s.ended
                self.messages.append({"role": "tool", "tool_call_id": tc.id, "name": tc.name,
                                      "content": json.dumps(result, ensure_ascii=False),
                                      "_native_gemini": native})
            if text and any(tc.name == "confirm_order" for tc in res.tool_calls) and self.s.order_revision == rev0:
                # "Order confirmed!" in the same breath as a confirm_order the gate refused (harness 9 Dec, 120b):
                # the retailer must never hear a false confirmation
                self.s.emit("decision", decision="speech_held", reason="claimed a confirmation code refused",
                            draft=text[:80])
                text, floor = "", False
            asked = any(x.rstrip().endswith("?") for x in spoken)
            refused = [m for m in self.messages[-len(res.tool_calls):] if res.tool_calls and m.get("role") == "tool"
                       and json.loads(m["content"]).get("status") not in _FINE]
            if text and asked:
                # one question per turn: a second one after "1000 of which product?" (test call 10 Dec)
                self.s.emit("speech_guard", reason="second question in the same turn", draft=text[:80])
                text = ""
            elif text and text.endswith("?") and refused:
                # asked before seeing a refusal (stock, unclear product, identity): let it re-ask with the result
                self.s.emit("speech_guard", reason="question held: a tool refused", draft=text[:80])
                text, floor = "", False
            view = self.s._cart_view()
            if text and claims_unadded(text, view, self.s.repo.products.values()):
                self.s.emit("speech_guard", reason="claimed an item was added that is not in the cart", draft=text[:80])
                text, floor = "", False
            placed = bool(self.s.order and self.s.order.get("cart_version") == self.s.cart_version)
            if text and not placed and rb_status is None and looks_like_readback(text, view):
                # read the order out itself without the read-back step: code takes over the read-back
                if not res.tool_calls:   # drop the spoken-only message by identity (== could hit an older twin)
                    self.messages = [m for m in self.messages if m is not res.raw_assistant]
                rb_status = self._auto_readback()
            if rb_status == "ok" and self.s.readback_version != self.s.cart_version:
                rb_status = self.s.read_back_order().get("status")   # cart changed later in the same reply
            if rb_status in ("ok", "offer_cross_sell_first") and text and (mentions_order(text, view)
                                                                          or text.endswith("?")):
                # the model's own read-back is never spoken, nor its "shall I read the order?" (harness 9 Dec):
                # the code read-back or the cross-sell offer carries this turn's question
                text = ""
            say = [text] if text else []
            if rb_status == "ok" and not placed:
                line = render_readback(self.s._cart_view(), lang)
                say.append(line)
                self.s.emit("decision", decision="readback_by_code", reason="order read out from the cart by code")
            if res.raw_assistant is not None and any(m is res.raw_assistant for m in self.messages):
                res.raw_assistant["content"] = text
            for line_ in say:
                spoken.append(line_)
                if first_audio_s is None:
                    first_audio_s = time.perf_counter() - t0
                self._log("agent", line_, backend=res.backend)
                spoke_any = True
                yield line_
            if rb_status == "ok" and not placed:
                self.messages.append({"role": "assistant", "content": say[-1]})
                break   # the read-back ends with the question: the retailer answers next
            if rb_status == "offer_cross_sell_first":
                floor = False   # next round: the model makes the one cross-sell offer
            elif not res.tool_calls:
                break
            if (ended and spoke_any) or floor:
                break
            if any(x.rstrip().endswith("?") for x in spoken):
                break   # a question was asked: the retailer answers next
        if not spoke_any and not self.s.ended:
            # used every round on tools without speaking: one last call with tools disabled, so the retailer
            # hears an answer instead of "please repeat" after we actually understood them
            try:
                res = await self.llm.complete(system + " Now reply to the retailer in 1-2 sentences.",
                                              self.messages, TOOLS, force_text=True)
                text = cut_after_question(clean_speech(res.text))
                if text and claims_unadded(text, self.s._cart_view(), self.s.repo.products.values()):
                    self.s.emit("speech_guard", reason="claimed an item was added that is not in the cart",
                                draft=text[:80])
                    text = ""
                if text and not is_glitch(text) and not wrong_language(text, lang):
                    backends.append(f"{res.backend}:{res.latency_s:.2f}s/{res.tokens}t(forced-text)")
                    self.messages.append({"role": "assistant", "content": text})
                    self._log("agent", text, backend=res.backend)
                    spoke_any = True
                    yield text
            except RuntimeError:
                pass
        if not spoke_any and self.s.ended and lang in CLOSING_LINE:
            line = CLOSING_LINE[lang]   # "End the call" -> hung up without a word (test call 10 Dec)
            self._log("agent", line)
            spoke_any = True
            yield line
        if not spoke_any:
            line = FALLBACK_LINE.get(lang, FALLBACK_LINE["English"])
            self._log("agent", line, fallback=True)
            yield line
        if self.s.order_revision > rev0 and spoke_any and not self.s.ended:
            # order placed this turn and the agent has thanked them: close in code, the LLM often forgets end_call
            self.s.end_call("ORDER_PLACED", "closed by system after the confirmed order")
        self._compact_history()
        self.turn_metrics.append({"turn": len(self.turn_metrics) + 1, "first_text_s": round(first_audio_s or 0, 3),
                                  "total_s": round(time.perf_counter() - t0, 3), "llm_calls": backends,
                                  "lang": lang})
        self.s.emit("metrics", **self.turn_metrics[-1])

    def _compact_history(self, keep_last_user_turns: int = 1) -> None:
        """Shrink tool results from earlier turns to their status line. Keeps prompts small (free-tier
        tokens-per-minute) without losing facts: the cart state is re-sent by every cart tool result."""
        user_idx = [i for i, m in enumerate(self.messages) if m["role"] == "user"]
        if len(user_idx) <= keep_last_user_turns:
            return
        cutoff = user_idx[-keep_last_user_turns]
        last_cart_idx = max((i for i, m in enumerate(self.messages[:cutoff])
                             if m["role"] == "tool" and '"cart"' in m["content"]), default=-1)
        for i, m in enumerate(self.messages[:cutoff]):
            if m["role"] != "tool" or m.get("_compact") or i == last_cart_idx:
                continue
            try:
                data = json.loads(m["content"])
            except json.JSONDecodeError:
                continue
            slim = {k: data[k] for k in ("status", "order_id", "ticket_id", "callback_at", "disposition") if k in data}
            m["content"] = json.dumps(slim or {"status": "done"}, ensure_ascii=False)
            m["_compact"] = True

    def finalize(self) -> dict:
        """Persist the call log (transcript, trace, timings)."""
        if not self.s.ended:
            self.s.end_call("NO_ORDER", "call closed by system")
        log = {
            "call_id": self.s.call_id, "retailer_id": self.s.retailer_id,
            "started_at": self.s.started_at, "ended_at": datetime.now(config.IST).isoformat(timespec="seconds"),
            "disposition": self.s.disposition, "language_start": self.s.retailer.language,
            "languages_used": sorted({e.get("lang") for e in self.s.events if e["type"] == "transcript"} - {None}),
            "order": self.s.order, "tasks": self.s.tasks, "turn_metrics": self.turn_metrics,
            "language_history": self.lang.history, "events": self.s.events,
        }
        self.s.repo.save_call_log(log)
        return log
