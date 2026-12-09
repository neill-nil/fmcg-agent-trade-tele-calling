"""Demo server: call console UI + voice (WebRTC) + text calls + live event stream.

    uv run uvicorn gtagent.server:app --port 7860
"""
from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from gtagent import config
from gtagent.agent.core import Agent
from gtagent.agent.llm import default_router
from gtagent.data.loader import reset_runtime
from gtagent.data.repo import Repo
from gtagent.domain.session import CallSession
from gtagent.reco.engine import RecoEngine

STATIC = Path(__file__).parent / "static"


class EventBus:
    def __init__(self):
        self.subscribers: set[asyncio.Queue] = set()

    def publish(self, ev: dict) -> None:
        for q in list(self.subscribers):
            q.put_nowait(ev)


bus = EventBus()
state: dict = {"repo": None, "engine": None, "router": None, "webrtc": None, "active": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["repo"] = Repo()
    state["engine"] = RecoEngine(state["repo"])
    state["router"] = default_router("voice")   # 120b first (9 Dec: p50 0.38 s, p90 0.81 s), 20b races it past 1.2 s, Gemini if Groq is down
    from pipecat.transports.smallwebrtc.request_handler import SmallWebRTCRequestHandler
    state["webrtc"] = SmallWebRTCRequestHandler()
    yield
    await state["webrtc"].close()


app = FastAPI(lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


def _new_agent(retailer_id: str) -> Agent:
    repo, engine = state["repo"], state["engine"]
    s = CallSession(repo, engine, retailer_id, on_event=bus.publish)
    agent = Agent(s, state["router"])
    state["active"] = agent
    bus.publish({"type": "call_start", "call_id": s.call_id, "retailer_id": retailer_id,
                 "retailer": s.retailer.name, "language": s.retailer.language})
    return agent


@app.get("/")
async def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/queue")
async def queue():
    return state["engine"].call_queue()


@app.get("/api/retailer/{rid}")
async def retailer(rid: str):
    repo, engine = state["repo"], state["engine"]
    r, p = repo.retailers[rid], repo.preferences[rid]
    reco = engine.for_retailer(rid)
    return {
        "retailer": r.__dict__, "preferences": {**p.__dict__, "do_not_call": repo.is_dnc(rid)},
        "replenish": [l.__dict__ for l in reco.replenish],
        "out_of_stock_due": [{**l.__dict__, "alternative_label": repo.products[l.alternative].label if l.alternative else None}
                             for l in reco.out_of_stock_due],
        "cross_sell": reco.cross_sell.__dict__ if reco.cross_sell else None,
        "label_note": reco.label_note, "priority": reco.priority, "overdue": reco.overdue,
        "typical_order_value": reco.typical_order_value,
    }


@app.get("/api/outcomes")
async def outcomes():
    repo = state["repo"]
    return {"orders": repo.list_orders(), "tasks": repo.list_tasks(), "dnc": repo.list_dnc_updates()}


@app.get("/api/scenarios")
async def scenarios():
    return state["repo"].scenarios


@app.post("/api/reset")
async def reset():
    reset_runtime(state["repo"].db_path)
    return {"status": "ok"}


# ------------------------------------------------------------------ voice (WebRTC)
@app.post("/api/offer")
async def offer(request: Request):
    from pipecat.transports.smallwebrtc.request_handler import SmallWebRTCRequest
    from gtagent.voice.bot import run_voice_call
    body = await request.json()
    rid = (body.get("request_data") or body.get("requestData") or {}).get("retailer_id", "R027")
    if state["repo"].is_dnc(rid):
        return JSONResponse({"error": "Retailer is on the do-not-call list. Call blocked."}, status_code=403)
    req = SmallWebRTCRequest.from_dict({k: v for k, v in body.items() if k in ("sdp", "type", "pc_id", "restart_pc", "request_data", "requestData")})

    async def on_connection(conn):
        agent = _new_agent(rid)
        asyncio.create_task(run_voice_call(conn, agent, on_done=lambda log: bus.publish(
            {"type": "call_closed", "call_id": log["call_id"], "disposition": log["disposition"]})))

    answer = await state["webrtc"].handle_web_request(req, on_connection)
    return answer


@app.patch("/api/offer")
async def offer_patch(request: Request):
    from pipecat.transports.smallwebrtc.request_handler import IceCandidate, SmallWebRTCPatchRequest
    body = await request.json()
    req = SmallWebRTCPatchRequest(pc_id=body["pc_id"], candidates=[IceCandidate(**c) for c in body.get("candidates", [])])
    await state["webrtc"].handle_patch_request(req)
    return {"status": "ok"}


# ------------------------------------------------------------------ text calls
@app.websocket("/ws/text/{rid}")
async def text_call(ws: WebSocket, rid: str):
    await ws.accept()
    if state["repo"].is_dnc(rid):
        await ws.send_json({"type": "blocked", "message": "Retailer is on the do-not-call list. Call blocked."})
        await ws.close()
        return
    agent = _new_agent(rid)
    agent.s.emit("call_connected", mode="text")
    agent.opening()
    try:
        while not agent.s.ended:
            msg = await ws.receive_json()
            text = (msg.get("text") or "").strip()
            if text:
                async for _ in agent.respond(text):
                    pass
    except WebSocketDisconnect:
        pass
    finally:
        log = agent.finalize()
        bus.publish({"type": "call_closed", "call_id": log["call_id"], "disposition": log["disposition"]})
        try:
            await ws.close()
        except Exception:
            pass


# ------------------------------------------------------------------ live events
@app.websocket("/ws/events")
async def events(ws: WebSocket):
    await ws.accept()
    q: asyncio.Queue = asyncio.Queue()
    bus.subscribers.add(q)
    try:
        while True:
            ev = await q.get()
            await ws.send_text(json.dumps(ev, ensure_ascii=False, default=str))
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        bus.subscribers.discard(q)
