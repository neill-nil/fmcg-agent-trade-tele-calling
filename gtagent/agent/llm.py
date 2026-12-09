"""LLM backends behind one interface + a quota-aware router with failover.

Neutral message format = OpenAI chat format (system/user/assistant/tool + tool_calls).
Groq speaks it natively; the Gemini adapter converts (and keeps Gemini's raw content for its
own turns so thought signatures survive).

Why a router: free tiers are tight (Groq: 8K tokens/min per model). We track tokens used per
backend over a rolling minute and skip a backend that would overflow, and fail over on 429/5xx.
"""
from __future__ import annotations

import asyncio
import json
import time
from collections import deque
from dataclasses import dataclass, field

from gtagent import config


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict


@dataclass
class LLMResult:
    text: str
    tool_calls: list[ToolCall]
    backend: str
    latency_s: float
    tokens: int = 0
    raw_assistant: dict | None = None   # neutral assistant message to append to history


class BackendError(Exception):
    def __init__(self, msg: str, retryable: bool = True, cooldown_s: float = 20, provider_wide: bool = False):
        super().__init__(msg)
        self.retryable = retryable
        self.cooldown_s = cooldown_s
        self.provider_wide = provider_wide   # outage / auth / spend limit: skip every model of this provider


def _estimate_tokens(system: str, messages: list[dict], tools: list[dict]) -> int:
    chars = len(system) + len(json.dumps(tools)) + sum(
        len(json.dumps({k: v for k, v in m.items() if not k.startswith("_")}, ensure_ascii=False)) for m in messages)
    return int(chars / 3.2) + 300


# ---------------------------------------------------------------------------------------------- Groq
class GroqBackend:
    def __init__(self, model: str, tpm_limit: int | None = None, extra: dict | None = None):
        from groq import AsyncGroq
        self.model = model
        self.name = f"groq:{model}"
        self.tpm_limit = tpm_limit or config.GROQ_TPM
        self.extra = extra or {}
        # 8 s: slowest healthy 120b call seen was 4.4 s; past that the provider is in trouble, so fail over
        self.client = AsyncGroq(api_key=config.GROQ_API_KEY, max_retries=0, timeout=8)

    async def complete(self, system: str, messages: list[dict], tools: list[dict], force_text: bool = False) -> LLMResult:
        import groq
        msgs = [{"role": "system", "content": system}] + [
            {k: v for k, v in m.items() if not k.startswith("_")} for m in messages
        ]
        t0 = time.perf_counter()
        try:
            tool_kw = ({"tools": tools, "tool_choice": "none" if force_text else "auto"} if tools
                       else {})   # Groq rejects tool_choice=null
            r = await self.client.chat.completions.create(
                model=self.model, messages=msgs, temperature=0.4, max_tokens=600, **tool_kw, **self.extra,
            )
        except groq.RateLimitError as e:
            raise BackendError(f"{self.name} rate limited: {str(e)[:120]}", cooldown_s=30)
        except (groq.APIConnectionError, groq.APITimeoutError, groq.InternalServerError) as e:
            raise BackendError(f"{self.name} unavailable: {str(e)[:120]}", cooldown_s=15, provider_wide=True)
        except groq.BadRequestError as e:
            # e.g. model produced a malformed tool call; retry elsewhere
            raise BackendError(f"{self.name} bad request: {str(e)[:200]}", cooldown_s=0)
        except (groq.AuthenticationError, groq.PermissionDeniedError) as e:   # key revoked, spend limit
            raise BackendError(f"{self.name} auth: {str(e)[:120]}", cooldown_s=300, provider_wide=True)
        except groq.APIStatusError as e:   # 404 model retired, 413 too large, anything else: never crash the call
            raise BackendError(f"{self.name} status {e.status_code}: {str(e)[:120]}", cooldown_s=60)
        dt = time.perf_counter() - t0
        msg = r.choices[0].message
        calls = []
        for tc in msg.tool_calls or []:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            calls.append(ToolCall(tc.id, tc.function.name, args))
        assistant = {"role": "assistant", "content": msg.content or ""}
        if calls:
            assistant["tool_calls"] = [
                {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": json.dumps(c.args, ensure_ascii=False)}}
                for c in calls
            ]
        tokens = r.usage.total_tokens if r.usage else 0
        return LLMResult((msg.content or "").strip(), calls, self.name, dt, tokens, assistant)


# ---------------------------------------------------------------------------------------------- Gemini
class GeminiBackend:
    def __init__(self, model: str, tpm_limit: int = 250_000):
        from google import genai
        from google.genai import types
        self.types = types
        self.model = model
        self.name = f"gemini:{model}"
        self.tpm_limit = tpm_limit
        self.client = genai.Client(
            api_key=config.GEMINI_API_KEY,
            http_options=types.HttpOptions(timeout=30_000, retry_options=types.HttpRetryOptions(attempts=1)),
        )

    def _tools(self, tools: list[dict]):
        t = self.types
        decls = [t.FunctionDeclaration(name=x["function"]["name"], description=x["function"]["description"],
                                       parameters_json_schema=x["function"]["parameters"]) for x in tools]
        return [t.Tool(function_declarations=decls)]

    def _contents(self, messages: list[dict]):
        t = self.types
        contents = []
        pending_responses = []

        def flush():
            if pending_responses:
                contents.append(t.Content(role="user", parts=list(pending_responses)))
                pending_responses.clear()

        names_by_id: dict[str, str] = {}
        for m in messages:
            role = m["role"]
            if role == "tool":
                name = names_by_id.get(m.get("tool_call_id", ""), m.get("name", "tool"))
                if m.get("_native_gemini"):
                    pending_responses.append(t.Part(function_response=t.FunctionResponse(
                        name=name, response={"result": json.loads(m["content"])})))
                else:  # produced for another backend: flatten to text
                    pending_responses.append(t.Part(text=f"[tool {name} result] {m['content']}"))
                continue
            flush()
            if role == "user":
                contents.append(t.Content(role="user", parts=[t.Part(text=m["content"])]))
            elif role == "assistant":
                raw = m.get("_gemini_content")
                for tc in m.get("tool_calls", []) or []:
                    names_by_id[tc["id"]] = tc["function"]["name"]
                if raw is not None:
                    contents.append(raw)
                else:
                    parts = []
                    if m.get("content"):
                        parts.append(t.Part(text=m["content"]))
                    for tc in m.get("tool_calls", []) or []:
                        parts.append(t.Part(text=f"[called {tc['function']['name']} {tc['function']['arguments']}]"))
                    contents.append(t.Content(role="model", parts=parts or [t.Part(text="...")]))
        flush()
        return contents

    async def complete(self, system: str, messages: list[dict], tools: list[dict], force_text: bool = False) -> LLMResult:
        from google.genai import errors
        t = self.types
        cfg = t.GenerateContentConfig(
            system_instruction=system, tools=self._tools(tools) if tools else None, temperature=0.4,
            max_output_tokens=600,
            automatic_function_calling=t.AutomaticFunctionCallingConfig(disable=True),
            thinking_config=t.ThinkingConfig(thinking_level="minimal"),
        )
        t0 = time.perf_counter()
        try:
            r = await self.client.aio.models.generate_content(model=self.model, contents=self._contents(messages), config=cfg)
        except errors.ClientError as e:
            if getattr(e, "code", None) == 429:
                raise BackendError(f"{self.name} quota: {str(e)[:160]}", cooldown_s=60)
            raise BackendError(f"{self.name} client error: {str(e)[:200]}", cooldown_s=5)
        except errors.ServerError as e:
            raise BackendError(f"{self.name} server error: {str(e)[:160]}", cooldown_s=20)
        except Exception as e:  # timeouts etc.
            raise BackendError(f"{self.name} failed: {str(e)[:160]}", cooldown_s=20)
        dt = time.perf_counter() - t0
        cand = r.candidates[0] if r.candidates else None
        parts = (cand.content.parts if cand and cand.content and cand.content.parts else []) or []
        text = "".join(p.text for p in parts if getattr(p, "text", None) and not getattr(p, "thought", False))
        calls = []
        for i, p in enumerate(parts):
            if getattr(p, "function_call", None):
                fc = p.function_call
                calls.append(ToolCall(fc.id or f"g{int(time.time()*1000)}_{i}", fc.name, dict(fc.args or {})))
        assistant = {"role": "assistant", "content": text,
                     "_gemini_content": cand.content if cand else None}
        if calls:
            assistant["tool_calls"] = [
                {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": json.dumps(c.args, ensure_ascii=False)}}
                for c in calls
            ]
        tokens = r.usage_metadata.total_token_count if r.usage_metadata else 0
        return LLMResult(text.strip(), calls, self.name, dt, tokens or 0, assistant)


# ---------------------------------------------------------------------------------------------- Router
@dataclass
class _State:
    usage: deque = field(default_factory=deque)   # (timestamp, tokens)
    cooldown_until: float = 0.0

    def used_last_minute(self) -> int:
        now = time.time()
        while self.usage and now - self.usage[0][0] > 60:
            self.usage.popleft()
        return sum(t for _, t in self.usage)


class Router:
    """Try backends in priority order; skip ones that are cooling down or would exceed their TPM."""

    def __init__(self, backends: list, max_wait_s: float = 3.0, hedge_after_s: float | None = None,
                 hedge_with=None):
        self.backends = backends
        self.max_wait_s = max_wait_s
        self.hedge_after_s = hedge_after_s
        self.hedge_with = hedge_with   # backend for the hedge request (default: same backend again)
        self.state = {b.name: _State() for b in backends}
        self.log: list[dict] = []

    async def complete(self, system: str, messages: list[dict], tools: list[dict], force_text: bool = False) -> LLMResult:
        est = _estimate_tokens(system, messages, tools)
        errors = []
        deadline = time.time() + self.max_wait_s
        while True:
            for b in self.backends:
                st = self.state[b.name]
                if time.time() < st.cooldown_until:
                    continue
                if st.used_last_minute() + est > b.tpm_limit:
                    continue
                try:
                    res = await self._hedged(b, system, messages, tools, st, est, force_text)
                    st.usage.append((time.time(), res.tokens or est))
                    self.log.append({"backend": b.name, "latency_s": round(res.latency_s, 3), "tokens": res.tokens})
                    return res
                except BackendError as e:
                    st.cooldown_until = time.time() + e.cooldown_s
                    if e.provider_wide:   # one Groq timeout means the other Groq models would hang too
                        prefix = b.name.split(":")[0] + ":"
                        for other in self.backends:
                            if other.name.startswith(prefix):
                                self.state[other.name].cooldown_until = st.cooldown_until
                    errors.append(str(e))
            if time.time() >= deadline:
                raise RuntimeError("All LLM backends unavailable: " + " | ".join(errors[-4:] or ["quota saturated"]))
            await asyncio.sleep(1.0)  # everything busy: wait for a rolling-minute window to free up


    async def _hedged(self, b, system, messages, tools, st, est, force_text=False) -> LLMResult:
        """Tail-latency hedge: if the main model hasn't answered by ~its p75, fire the same request at a fast
        model and take whichever finishes first. Measured 8 Dec: gpt-oss-120b 0.3-4.4 s (spiky), gpt-oss-20b
        0.2-0.5 s (steady). Costs a few cents per thousand calls; removes the 4-10 s silences that kill a call."""
        if not self.hedge_after_s:
            return await b.complete(system, messages, tools, force_text)
        t0 = time.perf_counter()
        first = asyncio.create_task(b.complete(system, messages, tools, force_text))
        done, _ = await asyncio.wait({first}, timeout=self.hedge_after_s)
        if done:
            return first.result()
        st.usage.append((time.time(), est))
        tasks = {first, asyncio.create_task((self.hedge_with or b).complete(system, messages, tools, force_text))}
        err = None
        while tasks:
            done, tasks = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for t in done:
                if t.exception() is None:
                    for p in tasks:
                        p.cancel()
                    res = t.result()
                    res.latency_s = time.perf_counter() - t0
                    res.backend += "(hedged)"
                    return res
                err = t.exception()
        raise err


def default_router(profile: str = "voice", max_wait_s: float = 3.0) -> Router:
    """voice: latency first (Groq), Gemini as overflow. harness: Gemini first (latency irrelevant, quota larger)."""
    groq_main = GroqBackend("openai/gpt-oss-120b", extra={"reasoning_effort": "low", "include_reasoning": False})
    groq_alt = GroqBackend("qwen/qwen3.8-27b")
    groq_small = GroqBackend("openai/gpt-oss-20b", extra={"reasoning_effort": "low", "include_reasoning": False})
    gem = GeminiBackend("gemini-3.5-flash-lite")
    gem_alt = GeminiBackend("gemini-3.1-flash-lite")
    if profile == "harness":
        return Router([gem, gem_alt, groq_alt, groq_main], max_wait_s)
    if profile == "groq_only":
        return Router([groq_main, groq_alt], max_wait_s)
    hedge = GroqBackend("openai/gpt-oss-20b", extra={"reasoning_effort": "low", "include_reasoning": False})
    if profile == "balanced":   # 120b quality when Groq is quick; 20b answers whenever 120b passes 0.8 s
        return Router([groq_main, groq_alt, groq_small, gem], max_wait_s, hedge_after_s=0.8, hedge_with=hedge)
    if profile == "fast":   # 20b first: ~4x faster, half the price; guardrails in code carry correctness
        return Router([groq_small, groq_main, groq_alt, gem], max_wait_s, hedge_after_s=1.0, hedge_with=groq_main)
    return Router([groq_main, groq_alt, groq_small, gem, gem_alt], max_wait_s, hedge_after_s=1.2, hedge_with=hedge)
