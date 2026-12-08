"""Runs scenarios: simulated retailer (LLM) <-> agent (same Agent class as the voice pipeline).

    uv run python -m gtagent.harness.runner                  # all Hindi scenarios
    uv run python -m gtagent.harness.runner CS04 CS07        # selected
    uv run python -m gtagent.harness.runner --en             # English variants
"""
from __future__ import annotations

import asyncio
import json
import sys
import time
from datetime import datetime
from pathlib import Path

from gtagent import config
from gtagent.agent.core import Agent
from gtagent.agent.llm import GeminiBackend, GroqBackend, Router, default_router
from gtagent.data.loader import build_db
from gtagent.data.repo import Repo
from gtagent.domain.session import CallSession
from gtagent.harness.scenarios import EN_VARIANTS, SCENARIOS, Scenario
from gtagent.reco.engine import RecoEngine

SIM_SYSTEM = """You are role-playing a busy Indian kirana shop owner ({shop}, {city}) receiving a phone call from Marico.
Speak like a real shop owner on the phone: short (max 20 words), natural, a bit informal.
Language: {lang_rule}
SCENARIO you must follow: {script}
Rules: say only your own next line, no narration, no quotes. Never invent product codes.
When the agent reads back an order that matches what you want, give a clear yes (e.g. 'haan, confirm karo').
Reply exactly <END> only after the agent has said goodbye or that the order is placed and you have nothing to add."""

LANG_RULE = {
    "Hindi": "romanised Hinglish (Hindi in Latin letters, English product words), like 'haan bhai, 10 piece bhej do'.",
    "English": "simple Indian English only.",
}


def sim_router() -> Router:
    # qwen first: gpt-oss-20b intermittently returns empty lines, which ended calls early (false failures).
    return Router([GroqBackend("qwen/qwen3.8-27b"),
                   GroqBackend("openai/gpt-oss-20b", extra={"reasoning_effort": "low", "include_reasoning": False}),
                   GeminiBackend("gemini-3.1-flash-lite")])


async def simulate_line(sim: Router, sc: Scenario, s: CallSession, convo: list[dict], lang: str) -> str:
    system = SIM_SYSTEM.format(shop=s.retailer.name, city=s.retailer.city, lang_rule=LANG_RULE[lang], script=sc.script)
    for _ in range(3):
        res = await sim.complete(system, convo, [])
        text = res.text.strip().strip('"')
        if text:
            return text
    return "<END>"


async def run_one(sc: Scenario, lang: str, agent_router: Router, sim: Router, repo: Repo, engine: RecoEngine) -> dict:
    s = CallSession(repo, engine, sc.retailer_id)
    agent = Agent(s, agent_router, now_hhmm="15:30")
    convo: list[dict] = []            # from the simulator's perspective: agent = user, retailer = assistant
    opening = agent.opening()
    convo.append({"role": "user", "content": opening})
    t0 = time.time()
    error = None
    try:
        for _ in range(sc.max_turns):
            line = await simulate_line(sim, sc, s, convo, lang)
            if not line or "<END>" in line:
                break
            convo.append({"role": "assistant", "content": line})
            out = []
            async for seg in agent.respond(line):
                out.append(seg)
            convo.append({"role": "user", "content": " ".join(out)})
            if s.ended:
                break
    except Exception as e:  # keep the suite running
        error = f"{type(e).__name__}: {e}"
    log = agent.finalize()
    ctx = {"s": s, "agent": agent}
    results = []
    for name, fn in sc.checks:
        try:
            ok = bool(fn(ctx))
        except Exception as e:
            ok = False
            name += f" (check error {e})"
        results.append((name, ok))
    passed = all(ok for _, ok in results) and error is None
    turns = [m for m in agent.turn_metrics]
    return {
        "sid": sc.sid, "name": sc.name, "lang": lang, "retailer_id": sc.retailer_id, "passed": passed,
        "checks": results, "error": error, "disposition": s.disposition, "seconds": round(time.time() - t0, 1),
        "avg_turn_s": round(sum(m["total_s"] for m in turns) / max(len(turns), 1), 2),
        "transcript": [(e["role"], e["text"]) for e in s.events if e["type"] == "transcript"],
        "order": s.order, "tasks": s.tasks,
        "events": [e for e in s.events if e["type"] not in ("metrics", "stt_partial")],   # tool trace for debugging
    }


async def main(argv: list[str]) -> None:
    lang = "English" if "--en" in argv else "Hindi"
    wanted = [a for a in argv if not a.startswith("--")]
    pool = [sc for sc in SCENARIOS if (not wanted or sc.sid in wanted)]
    if lang == "English" and not wanted:
        pool = [sc for sc in pool if sc.sid in EN_VARIANTS]
    profile = ("groq_only" if "--groq" in argv else "voice" if "--voice-llm" in argv
               else "fast" if "--fast" in argv else "balanced" if "--balanced" in argv else "harness")

    db = config.ROOT / "data" / "harness.db"
    build_db(db)                       # fresh state per run (stock holds, DNC updates...)
    repo = Repo(db)
    engine = RecoEngine(repo)
    agent_router, sim = default_router(profile, max_wait_s=90), sim_router()
    sim.max_wait_s = 90

    out_dir = config.RUNS_DIR / "harness" / datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for sc in pool:
        r = await run_one(sc, lang, agent_router, sim, repo, engine)
        rows.append(r)
        mark = "PASS" if r["passed"] else "FAIL"
        fails = [n for n, ok in r["checks"] if not ok]
        print(f"{mark} {sc.sid:5} {sc.name:34} {r['disposition'] or '-':13} {r['avg_turn_s']:>5}s/turn "
              f"{'' if r['passed'] else fails} {r['error'] or ''}", flush=True)
        (out_dir / f"{sc.sid}_{lang}.json").write_text(json.dumps(r, ensure_ascii=False, indent=2, default=str))
    n = sum(r["passed"] for r in rows)
    print(f"\n{n}/{len(rows)} passed ({lang}). Logs: {out_dir}")
    summary = ["| Scenario | Lang | Result | Failed checks |", "|---|---|---|---|"]
    for r in rows:
        summary.append(f"| {r['sid']} {r['name']} | {r['lang']} | {'PASS' if r['passed'] else 'FAIL'} | "
                       f"{', '.join(n for n, ok in r['checks'] if not ok) or (r['error'] or '')} |")
    (out_dir / "summary.md").write_text("\n".join(summary))


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1:]))
