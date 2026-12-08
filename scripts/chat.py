"""Text-mode call: you play the retailer.

    uv run python -m scripts.chat R027            # voice-profile router (Groq first)
    uv run python -m scripts.chat R027 --harness  # Gemini first
"""
import asyncio
import json
import sys

from gtagent.agent.core import Agent
from gtagent.agent.llm import default_router
from gtagent.data.repo import Repo
from gtagent.domain.session import CallSession
from gtagent.reco.engine import RecoEngine


def show(ev: dict) -> None:
    if ev["type"] in ("cart", "decision", "order", "task", "language_switch", "identity", "error"):
        brief = {k: v for k, v in ev.items() if k not in ("t", "cart", "order", "history")}
        print(f"   \033[90m[{ev['type']}] {json.dumps(brief, ensure_ascii=False)[:220]}\033[0m")


async def main():
    rid = sys.argv[1] if len(sys.argv) > 1 else "R027"
    profile = "harness" if "--harness" in sys.argv else "voice"
    repo = Repo()
    engine = RecoEngine(repo)
    if repo.is_dnc(rid):
        print(f"{rid} is on the do-not-call list. Call blocked.")
        return
    s = CallSession(repo, engine, rid, on_event=show)
    agent = Agent(s, default_router(profile))
    print(f"--- calling {s.retailer.name} ({s.retailer.city}, {s.retailer.language}) ---")
    print("AGENT:", agent.opening())
    while not s.ended:
        try:
            user = input("YOU: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not user:
            continue
        async for seg in agent.respond(user):
            print("AGENT:", seg)
        m = agent.turn_metrics[-1]
        print(f"   \033[90m({m['total_s']}s, {', '.join(m['llm_calls'])})\033[0m")
    log = agent.finalize()
    print("--- disposition:", log["disposition"])
    if log["order"]:
        print(json.dumps(log["order"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
