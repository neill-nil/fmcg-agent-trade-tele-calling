"""Automated voice smoke test: a headless WebRTC 'phone' plays a pre-recorded retailer track into the
voice agent and records what the agent says back. Prints the event stream (transcripts, cart, latency).

    uv run python -m scripts.voice_smoke R027 tests/audio/retailer_R027.wav
"""
import asyncio
import json
import sys

import aiohttp
from aiortc import RTCPeerConnection, RTCSessionDescription
from aiortc.contrib.media import MediaPlayer, MediaRecorder

URL = "http://localhost:7860"


async def main(rid: str, wav: str, seconds: float = 65):
    pc = RTCPeerConnection()
    player = MediaPlayer(wav)
    pc.addTransceiver(player.audio, direction="sendrecv")
    pc.addTransceiver("video", direction="recvonly")
    recorder = MediaRecorder(f"runs/voice_smoke_{rid}.wav")

    @pc.on("track")
    def on_track(track):
        if track.kind == "audio":
            recorder.addTrack(track)

    async with aiohttp.ClientSession() as http:
        events = await http.ws_connect(URL.replace("http", "ws") + "/ws/events")

        async def read_events():
            async for m in events:
                ev = json.loads(m.data)
                t = ev["type"]
                if t == "transcript":
                    print(f"[{ev['role']:8}] {ev['text']}")
                elif t in ("cart", "decision", "order", "language_switch", "call_end", "error"):
                    print(f"   <{t}> " + json.dumps({k: v for k, v in ev.items() if k in ("product", "qty", "decision", "reason", "to", "disposition", "message")}, ensure_ascii=False))
                elif t == "voice_latency":
                    print(f"   <voice-to-voice {ev['seconds']}s>")
                elif t == "metrics":
                    print(f"   <agent turn {ev['total_s']}s via {ev['llm_calls']}>")
        reader = asyncio.create_task(read_events())

        await pc.setLocalDescription(await pc.createOffer())
        while pc.iceGatheringState != "complete":
            await asyncio.sleep(0.1)
        async with http.post(URL + "/api/offer", json={"sdp": pc.localDescription.sdp, "type": "offer",
                                                       "request_data": {"retailer_id": rid}}) as r:
            ans = await r.json()
        await pc.setRemoteDescription(RTCSessionDescription(sdp=ans["sdp"], type=ans["type"]))
        await recorder.start()
        await asyncio.sleep(seconds)
        await recorder.stop()
        await pc.close()
        await asyncio.sleep(2)
        reader.cancel()


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else "R027",
                     sys.argv[2] if len(sys.argv) > 2 else "tests/audio/retailer_R027.wav"))
