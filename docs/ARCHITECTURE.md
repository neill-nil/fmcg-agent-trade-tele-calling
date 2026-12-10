# Architecture (Deliverable B)

## The idea in one paragraph

Most voice-agent prototypes connect a speech platform to a language model and let the model run the call. That sounds good in a demo. In practice it guesses products, ignores stock, and confirms orders the retailer never agreed to.

This design splits the work:
- **The model handles the conversation.**
- **Deterministic code owns every decision that can cost money or trust.** That covers the cart, stock, prices, units, the confirmation gate, tickets and do-not-call.

The model calls tools. The code validates each call against what the retailer actually said and either applies it or refuses with a reason. The model then has to follow that reason.

## Overview

```
        Nightly batch (prototype: computed when the server starts)
 Excel ─► loader + validation ─► SQLite ─► recommendation engine ─► call brief per retailer ─► ranked call queue
                                                                            │
 ┌────────────────────────────── one live call ─────────────────────────────▼───────────────────────────────┐
 │                                                                                                          │
 │  browser mic ─► VAD ─► Sarvam STT ─► end-of-turn ─► language policy ─► LLM (tools) ─► speech guards ─► Sarvam TTS ─► speaker
 │   (WebRTC)    Silero   Saaras v4     0.5 s rule     detector + rule     Groq 120b       repeat / false-claim    Bulbul v4
 │                                                                         │    ▲            checks
 │                                                          tool call      ▼    │ result (ok / refused + why)
 │                     ┌───────────────────── domain layer (pure Python) ─────────────────────┐            │
 │                     │ identity gate · product resolver · unit parser · stock + reservations │            │
 │                     │ cart with versions · confirmation gate · "did the retailer say it?"   │            │
 │                     │ checks · suggestion tracker · ticket / do-not-call checks             │            │
 │                     └──────────────────────────────────────────────────────────────────────┘            │
 └───────────────────────────┬──────────────────────────────────────────┬─────────────────────────────────┘
                             ▼                                          ▼
         order JSON (idempotency key) ─► DMS outbox      tasks: callback · complaint · escalation ·
                                                          discount request · market insight · do-not-call
                             │
                             ▼
              call console: queue · live transcript · cart · decision trace · outcomes (event stream)
```

The same `Agent` object drives all three surfaces: the voice call, the typed text call in the console, and the automated test harness. What is tested is what is demoed.

## Components and choices

| Layer | Choice | Why | Considered and rejected |
|---|---|---|---|
| Voice transport | Browser WebRTC (Pipecat `SmallWebRTCTransport`) | The brief requires simulated or consent-based calls. A browser call shows the identical agent with zero telephony risk. | Real phone network (PSTN) for the prototype: needs DLT/A2P registration, and adding it later is a transport swap, not a rewrite |
| Orchestration | Pipecat 1.18, open source | Python, official Sarvam services, voice activity detection, barge-in. No black box between us and the guardrails. | Managed voice platforms: per-minute fees at scale, and guardrails we can't inspect. LiveKit: equally good, but needs a media server, so it's on the production roadmap |
| Turn taking | Silero VAD (0.4 s stop) plus a 0.5 s end-of-turn silence rule. Barge-in cancels the agent's speech. | Kirana owners talk in short bursts and interrupt. The agent must stop talking when they do. | Fixed push-to-talk |
| Speech-to-text | Sarvam Saaras v4, "codemix" mode, with brand names as key terms | Built for Indian code-mixed speech. Covers all 10 dataset languages, including Assamese. Indian provider. | Deepgram and Google (weaker on Hinglish). Self-hosted Whisper (mangles Hinglish; kept as a fallback idea) |
| Language policy | Our own detector plus a switching rule (`agent/langdetect.py`) | *"500 ml ke 15 aur 200 ml ke 10 de dijiye"* is Latin script and full of English words, but it is Hindi. Generic detectors flip-flop on this. | Trusting the speech recogniser's language tag alone |
| Conversation model | Groq `gpt-oss-120b`. A router races it with `gpt-oss-20b` when a reply takes over 1.2 s, and fails over to Gemini Flash-Lite (free tier) if Groq is down. | Fast enough for voice (median 0.38 s) with reliable tool calling and good Hinglish. One multilingual model and no translation layer, so there are fewer hops and fewer errors. | A translate → English model → translate pipeline: +2 hops and stilted Hindi. Speech-to-speech models: opaque tool gating and weak Odia/Assamese |
| Text-to-speech | Sarvam Bulbul v4-flash with a native voice per language | Natural Indian voices. Brand names stay in English inside Indic sentences. Fast first audio. | Bulbul v3 (slower, costlier, said "Saffola Good"). Gemini TTS (preview, slower) |
| Conversation control | Hybrid: one persona prompt, plus per-turn hints computed by code, plus tools that code validates | A free-form prompt confirms orders it shouldn't. A rigid state machine sounds robotic and breaks when a complaint arrives mid-order. | Both extremes |
| Recommendations | Transparent rules plus peer similarity, computed before the call (`reco/engine.py`) | The purchase history is a snapshot with no time series, so ML has nothing to learn from. Sales teams need to see *why*. Zero call-time latency. | ML forecasting (no training signal). Live product search (the 20-SKU catalogue fits in the prompt) |
| Storage | SQLite with a schema that mirrors a production Postgres design | Zero operations for a prototype | — |
| Integration | Order JSON with an idempotency key, written to a DMS outbox | This is the contract a distributor's order system would receive. Retries can't create duplicate orders. | — |
| Console | FastAPI plus a single HTML page with a live event stream | Shows the agent's reasoning: cart, decisions, outcomes. | A heavy front-end framework: the brief explicitly devalues visual polish |

## Life of one turn

1. **The retailer stops speaking.** VAD waits 0.4 s of silence, then the end-of-turn rule waits 0.5 s.
2. **Speech-to-text.** Sarvam returns the transcript and a language guess.
3. **Language policy.** It decides the reply language for this turn. If it changed, the voice switches too.
4. **Code annotates the turn before the model sees it.** It records what the agent had said that this reply answers, and adds hints such as:
   - "next due item to suggest";
   - "retailer turned a suggestion down: ask what they need";
   - "retailer asked never to be called again".
5. **The model replies and/or calls tools.** Each tool call goes through the domain layer, which applies it or refuses with a reason the model must act on.
6. **Tools run before any of the reply is spoken** (they are local and take milliseconds), so the words can be checked against what code decided. **Speech guards:**
   - the **read-back is written by code** from the cart, in the reply language, and replaces the model's own version. If the model reads the order out without the read-back step, code catches it (a question stating the cart's exact total), runs the step itself and speaks its own version;
   - text in the wrong language or garbled text is regenerated;
   - a sentence that repeats what was already said this turn is dropped;
   - an "order confirmed" spoken alongside a confirmation the code refused is held back, so the retailer never hears a false confirmation.
7. **Text-to-speech** speaks each sentence as soon as it exists.

**Measured:** gpt-oss-120b on Groq, 73 calls across 7 scenarios on 9 Dec 2026: median 0.38 s, 90th percentile 0.81 s, worst 2.29 s. Speech recognition and synthesis stream around that.

## What the code enforces (the guardrails)

Every row below exists because a model, in a simulated call, did the wrong thing at least once.

| Guard | What it prevents |
|---|---|
| Identity gate | No order history or brief before the person confirms they are the shop. "Hello" is not a confirmation: the agent asks once more. A wrong party gets nothing. |
| Product resolver returns candidates, never a guess | "Chhoti bottle" or "Parachute 200 ml" with several matching lines → the agent must ask which one. |
| The product line must come from the retailer | The model choosing Parachute Aloe Vera when the retailer said "Parachute 200 ml". |
| The pack size must come from the retailer | The model picking 500 ml when the product line has 200 ml, 500 ml and 1 L. |
| The quantity must be a number the retailer said, or the one we proposed and they accepted | "Haan" turning into a quantity nobody said; 24 pieces per box invented. |
| A suggested item needs our pitch plus their acceptance | Items the retailer never agreed to appearing in the cart. |
| Box, peti or carton → ask for pieces | The master data has no box size, so the agent never guesses one. |
| Stock at the mapped distributor, with reservations held during the call | Overselling a distributor's stock. Two calls promising the same last units. |
| Unusual quantity or order value → re-confirm | Speech recognition hearing "fifteen" as "fifty". |
| Read-back written by code from the cart, once per change | Garbled product names ("Parachelta"), skipped lines, and the retailer having to hear the order and say yes four times. |
| Confirmation gate: the cart must be unchanged since the read-back **and** the retailer's own words must be an explicit yes | Orders placed on "hmm", on a paraphrase, or after a change that was never read back. |
| A spoken "order confirmed" is held until code places the order | The retailer being told the order was placed when it wasn't. |
| "Added" is never said for an item that is not in the cart | An item silently dropped while the retailer is told it was added. |
| One question per turn; a question written before a tool refusal is held | Two questions in one breath; asking "anything else?" while a stock limit goes unmentioned. |
| An item is added in one step from the retailer's words | Long multi-item orders running out of steps (a 4-item order dropped its last item in a test call). |
| Suggestions stop at the first "no", and resume only if the retailer asks | Agent pushiness. The retailer listening to a list. |
| Cross-sell: once, before the read-back, never after a complaint; a paid trial, never called free | Pushy upselling and false promises. |
| Tickets (complaint, discount, market insight) only if the retailer's words raised them; one per type per call | Invented complaints and duplicate tickets polluting sales-team queues. |
| Do-not-call only if the retailer's words ask for it ("call me later" doesn't count) | Losing a retailer because they said "not now". |
| No hang-up on an unconfirmed cart, or right after asking a question | Dropping a half-taken order. |
| No discount tool exists | The agent cannot promise a scheme. It logs the request for the sales team. |

## Reliability

- **Model failover:**
  - The router tries gpt-oss-120b → qwen3.8-27b → gpt-oss-20b on Groq, then Gemini 3.5 Flash-Lite and 3.1 Flash-Lite.
  - **Timeouts and outages:** an 8 s timeout, an outage or an auth error takes every Groq model out of rotation at once, so the call moves straight to Gemini instead of waiting on each Groq model in turn.
  - **Verified 9 Dec:** with the Groq key revoked, Gemini completed a full order call.
- **Tail latency:** when the main model hasn't answered in 1.2 s, the same request goes to gpt-oss-20b and the first answer wins.
- **Never a dead line:**
  - an agent error never ends the call;
  - if every model fails, the agent says a short "one moment" line in the retailer's language;
  - if tools used every round without speech, one final text-only reply is forced.
- **Idempotent orders:** the key is `call_id:cart_version`. A retry or a re-confirmation can't create a second order.

## Data findings that shaped the design

The brief asks candidates to work with imperfect, interconnected data. These findings changed the build:

| Finding | Design response |
|---|---|
| R001 Sharma Traders, the retailer in the brief's own sample dialogue, is marked **do-not-call** | The queue blocks it. The demo uses other retailers. |
| Purchase history is a snapshot (10 SKUs per retailer, one row each), not a log | Explainable rules instead of ML forecasting |
| `Cross_Sell_Opportunity` labels contradict history (e.g., every "Saffola Oats cross-sell" retailer already buys Oats). 21 of 100 labels are inconsistent. | Cross-sell is computed from gaps and peer behaviour. A label adds weight only when it is consistent with history. |
| For 125 of 200 distributor-SKU pairs, mapped retailers' monthly demand exceeds stock. 46 due lines are out of stock. | Fair-share caps on suggestions, hard caps on acceptance, and in-stock alternatives |
| No box/carton conversions in the master data | Never guess. Ask for pieces. |
| The README says 100 inventory rows and 20 scenarios; the data has 200 rows and 19 scenarios | Noted in assumptions |
| Sarvam has no generally available Assamese TTS (5 retailers) | Bengali-voice fallback, stated openly |
| 40% of retailers prefer the 17:00–19:00 window | A peak no fixed human team absorbs, but elastic AI capacity does. This is part of the scale case. |

## Integration contract: the order record

Each confirmed order is written as JSON to the DMS outbox (`runs/dms_outbox/`), one file per order revision:

```json
{
  "order_id": "ORD-R044-B27C1D", "revision": 1, "idempotency_key": "CEFC2EE90F6:1",
  "call_id": "CEFC2EE90F6", "channel": "ai_telecall",
  "retailer_id": "R044", "retailer_name": "National Provisions", "distributor_id": "D005",
  "business_date": "2026-11-20",
  "lines": [{ "sku_id": "P001", "product": "Parachute Coconut Oil 500 ml", "pack_size": "500 ml",
              "qty_units": 4, "selling_unit": "piece", "unit_price_inr": 176.0, "line_value_inr": 704.0,
              "source": "requested", "stock_at_capture": 125 }],
  "order_value_inr": 704.0, "currency": "INR", "price_basis": "distributor_billing_price",
  "status": "CONFIRMED",
  "confirmation": { "status": "explicit_yes", "retailer_utterance": "haan sahi hai",
                    "cart_version": 1, "confirmed_at": "2026-12-09T16:44:32+05:30" }
}
```

- **`source`** tells the sales team which lines the retailer asked for (`requested`), which came from a due-item suggestion (`suggested`), and which came from the cross-sell. That is the basis for measuring the agent's incremental value.
- **`retailer_utterance`** is the evidence of consent.

**Other records:**
- **Tasks:** callback, complaint, escalation, discount request, market insight, each with its call ID.
- **Do-not-call updates.**
- **Call logs:** disposition, languages used and the full event trace.

## Testing

- **Unit tests (66, offline):** every guard, the confirmation classifier (Hindi and English yes/no, including *"जी नहीं, order confirm करिए"*), units, the resolver, language switching, and a regression test for each bug found in simulated calls.
- **Scenario harness:**
  - **Setup:** all 19 dataset scenarios. A second model plays the retailer from a script, so dozens of full calls cost cents and need no audio.
  - **Assertions:** on the final structured state (order lines, tickets, disposition), not on how the transcript reads.
  - **Results:** see the README.
- **Voice smoke test:** a headless WebRTC client plays a recorded retailer track into the live pipeline and records the agent's audio.
