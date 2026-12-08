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
from gtagent.agent.langdetect import LanguageState
from gtagent.agent.llm import Router
from gtagent.agent.prompt import TOOLS, greeting, system_prompt
from gtagent.domain.session import CallSession

FALLBACK_LINE = {
    "Hindi": "माफ़ कीजिए, एक बार फिर से बोलेंगे?",
    "English": "Sorry, could you say that once more?",
}
TECH_FAIL_LINE = {
    "Hindi": "माफ़ कीजिए, थोड़ी तकनीकी दिक्कत है। हमारी टीम आपको जल्दी call करेगी।",
    "English": "Sorry, we're having a technical issue. Our team will call you back shortly.",
}


_TAG_RX = re.compile(r"\[(reply_in|awaiting|tool|called|lang)[^\]]*\]", re.I)


def clean_speech(text: str) -> str:
    """Strip control tags / markdown the model sometimes echoes; this text goes to TTS."""
    text = _TAG_RX.sub("", text)
    text = re.sub(r"\([^)]*\)", "", text)
    text = re.sub(r"[*_#`]+", "", text)
    return re.sub(r"\s+", " ", text).strip()


class Agent:
    def __init__(self, session: CallSession, llm: Router, now_hhmm: str | None = None, max_rounds: int = 6):
        self.s = session
        self.llm = llm
        self.max_rounds = max_rounds
        self.now_hhmm = now_hhmm or datetime.now(config.IST).strftime("%H:%M")
        self.lang = LanguageState(preferred=session.retailer.language)
        self.system = system_prompt(session, self.now_hhmm)
        self.messages: list[dict] = []
        self.turn_metrics: list[dict] = []

    # ------------------------------------------------------------------ helpers
    def _log(self, role: str, text: str, **extra) -> None:
        self.s.emit("transcript", role=role, text=text, lang=self.lang.current, **extra)

    def opening(self) -> str:
        text = greeting(self.lang.current, self.s.retailer.name)
        self.messages.append({"role": "assistant", "content": text})
        self._log("agent", text)
        return text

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
        lang, switched = self.lang.update(user_text, stt_lang, stt_prob)
        self._log("retailer", user_text, switched=switched)
        if switched:
            self.s.emit("language_switch", to=lang, history=self.lang.history[-1])
        tag = f"[reply_in={lang}]"
        if switched:
            tag += " (retailer switched language: continue the same conversation in this language)"
        self.messages.append({"role": "user", "content": f"{tag} {user_text}"})

        spoke_any = False
        first_audio_s = None
        backends = []
        for _ in range(self.max_rounds):
            try:
                res = await self.llm.complete(self.system, self.messages, TOOLS)
            except RuntimeError as e:
                self.s.emit("error", message=str(e))
                line = TECH_FAIL_LINE.get(lang, TECH_FAIL_LINE["English"])
                self._log("agent", line)
                yield line
                return
            backends.append(f"{res.backend}:{res.latency_s:.2f}s/{res.tokens}t")
            self.messages.append(res.raw_assistant)
            res.text = clean_speech(res.text)
            if res.text:
                if first_audio_s is None:
                    first_audio_s = time.perf_counter() - t0
                self._log("agent", res.text, backend=res.backend)
                spoke_any = True
                yield res.text
            if not res.tool_calls:
                break
            native = res.backend.startswith("gemini")
            ended = False
            for tc in res.tool_calls:
                result = self.s.call_tool(tc.name, tc.args)
                if tc.name == "verify_identity":
                    result = self._attach_brief(result)
                if tc.name == "end_call":
                    ended = True
                self.messages.append({"role": "tool", "tool_call_id": tc.id, "name": tc.name,
                                      "content": json.dumps(result, ensure_ascii=False),
                                      "_native_gemini": native})
            if ended and spoke_any:
                break
        if not spoke_any:
            line = FALLBACK_LINE.get(lang, FALLBACK_LINE["English"])
            self._log("agent", line, fallback=True)
            yield line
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
