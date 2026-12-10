# Roadmap: scaling to 5 lakh outlets a day (Deliverable B) and prototype to production (Deliverable E)

## Part 1. Calling 5 lakh outlets a day

### Load model (assumptions to tune)

| Quantity | Value | How it's derived |
|---|---|---|
| Connected calls per day | 5,00,000 | Target |
| Average connected call | 2.5 min | Assumption: a focused reorder call (permission, 3–5 lines, read-back) |
| Connect rate | 60% | Assumption → about 8.3 lakh dial attempts per day |
| Share in the 17:00–19:00 window | 40% | From the dataset's calling-window preferences |
| **Peak concurrent calls** | **≈ 4,200** | 2,00,000 calls × 2.5 min ÷ 120 min. About 5–6K channels including ringing |
| Off-peak concurrent calls | ≈ 1,400 | 3,00,000 calls × 2.5 min over the other ~9 calling hours |
| Model tokens per day | ≈ 1,400 crore (14 billion) | 28K tokens per call (measured) × 5 lakh |

A human team can't absorb a two-hour peak that holds 40% of the day's demand. Elastic AI capacity can, and that peak is the core of the scale argument.

### Target architecture

```
DMS + secondary-sales feeds ─► nightly brief job (warehouse SQL/Spark) ─► briefs + call plan (Postgres / Redis)
                                                                              │
                         dialer / scheduler: windows, retries, callbacks, do-not-call check at dial time,
                         calls-per-second limits per number series
                                                                              │
              SIP trunks (Indian CPaaS, TRAI 1600-series) ─► media layer (Pipecat or LiveKit telephony)
                                                                              │
         stateless agent workers on Kubernetes, autoscaled on queue depth (the domain layer is unchanged)
            │                 │                    │                     │
     speech router      model router        stock service          order service ─► DMS connectors
     per language,      2 providers +       real-time distributor   (idempotent, with acks
     with failover      self-hosted         stock + reservations    and order status)
                        open-weight model   (Redis)
            │
  event stream ─► warehouse ─► dashboards, QA sampling, ticket routing to the salesman app / CRM
```

### Key decisions at scale

- **Stateless workers, unchanged domain layer:**
  - The prototype already keeps all business rules in a framework-free Python layer.
  - At scale, the same code runs in many workers.
  - Pipecat (or LiveKit, for its SIP dispatch) only carries audio.
- **Models:**
  - `gpt-oss-120b` is an **open-weight** model. The same model we demo on Groq can be self-hosted on GPUs in an Indian cloud region, which matters for DPDP and for price at 14 billion tokens a day.
  - Keep two hosted providers as overflow and failover. The router and failover already exist in `agent/llm.py`.
- **Prompt caching:** the system prompt and the retailer brief form a stable prefix on every turn, by design. Cached input is billed at a fraction of the price and served faster.
- **Speech:**
  - Route by language to the best vendor, with automatic failover.
  - For the top 3–4 languages by volume, move to self-hosted Indian speech models (e.g., AI4Bharat IndicConformer) to cut the largest per-minute costs.
  - Cache fixed phrases (greetings, closings) as pre-rendered audio.
- **Stock:** reservations move from SQLite to a real-time stock service fed by the DMS. Fair-share caps are recomputed intraday as orders land.
- **Quality gate in CI:** every prompt or model change must pass the scenario harness (the 19 scenarios, plus per-language suites and recorded-audio tests) before release. Release it as a canary to 1% of calls first.
- **Observability:** per-call traces are already structured events. At scale they feed:
  - latency SLOs (time to first audio);
  - guard-block rates by type;
  - read-back correction rates;
  - accuracy dashboards.
  
  A spike in blocks or corrections is an early warning that a model or prompt has regressed.

### Cost at scale

- **Total:** about ₹5–7 per connected call (see [IMPACT.md](IMPACT.md)), which is about ₹25–35 lakh a day at 5 lakh calls before levers.
- **Biggest levers:**
  - telephony rates;
  - self-hosted speech;
  - phrase caching;
  - prompt caching;
  - calling only outlets with due, in-stock products, which raises orders per call and lowers cost per order.

### Compliance

- **Telecom (TRAI TCCCPR, including the 2026 amendments):**
  - commercial calls from designated number series;
  - AI and automated calls declared;
  - DND preferences respected.
- **Retailer opt-in** for AI calls, captured during distributor onboarding.
- **DPDP Act:**
  - consent and a stated purpose;
  - a retention policy for recordings and transcripts;
  - data hosted in India;
  - PII masked in logs.
- **Disclosure at the start of every call:** that it is an AI assistant calling on behalf of Marico, and that the call may be recorded.

### Rollout

| Phase | Scope | Gate to move on |
|---|---|---|
| 1. Pilot | 1 distributor, Hindi, about 500 outlets, A/B vs human telecallers | Accuracy ≥ 99%, opt-out no worse than human, strike rate within 5 points |
| 2. Expand | 10 distributors, 3 languages (Hindi, Tamil, Marathi/Gujarati) | The same KPIs held per language. Native-speaker QA sign-off |
| 3. Regional | All languages with native voices, 1 lakh outlets a day | Cost per order below human. Peak-window SLOs met |
| 4. National | 5 lakh outlets a day | Ongoing KPI monitoring, with per-language and per-distributor dashboards |

## Part 2. From prototype to production

| Area | Prototype today | Needed for production |
|---|---|---|
| Telephony | Browser WebRTC call | SIP trunks through an Indian CPaaS, 1600-series numbers, 8 kHz audio tuning, answering-machine and IVR detection |
| Data | Excel snapshot, business date frozen at 20 Nov 2026 | Daily feeds from DMS and secondary sales. Purchase *logs*, not snapshots |
| Inventory | Snapshot plus in-call reservations | Real-time distributor stock with reservations, synced both ways |
| Orders | JSON written to a DMS outbox, with an idempotency key | DMS APIs per distributor system, with acknowledgements, rejections and order-status updates |
| Credit and schemes | Not in the data. The agent never mentions schemes; discount asks become tickets | A credit-limit and outstanding check before confirmation (distributors refuse overdue accounts). A table of active schemes, so the agent can state *real* offers |
| Delivery questions | Noted for the sales team | An order-status lookup ("kab aayega?" is the question retailers ask most) |
| Catalogue | 20 SKUs in the prompt, alias plus fuzzy resolver | Hundreds of SKUs and regional names: an in-process lexical, phonetic and embedding retriever in front of the same resolver |
| Recommendations | Rules on a snapshot, peer similarity | Demand forecasts from transaction logs. Learning from accept/decline outcomes (e.g., don't lead with an item the retailer declined last time) |
| Languages | Hindi, Hinglish and English tested deeply; Telugu tested live; others configured | Native-speaker QA per language. Assamese TTS. Number words for regional languages, so the quantity checks work in every script |
| Human handoff | Tickets with callback requests | Warm transfer to a live telecaller during the call, with the transcript and cart attached |
| Quality assurance | Live decision trace per call | Sampled call review, prioritised by guard blocks and read-back corrections. Alerting on regressions |
| Security | API keys in a local `.env` | A secrets manager, role-based access, PII masking, and audit logs of every order and do-not-call change |
| Testing | 66 unit tests, a 19-scenario simulated-retailer harness, a voice smoke test | The harness in CI as a release gate, per-language suites, real recorded audio (noise, accents), load tests at peak concurrency |

## Part 3. Next features for the retailer (ranked by how much effort they save)

1. **"Pichhli baar jaisa bhej do".** Load the usual order in one sentence: last quantities, capped by stock, then a single read-back. The whole order takes two replies.
2. **Remember declines across calls.** Don't open with the product the retailer turned down last time.
3. **Hold handling.** On *"ek minute, customer aaya hai"*, wait quietly. After silence, check once ("aap sun rahe hain?"). If they're gone, keep the cart and schedule a callback instead of dropping it.
4. **Resume a dropped call.** On the next call: *"last time we noted Parachute 500 ml × 10. Shall I place it?"*
5. **Add items after confirming.** *"Aur 5 Livon bhi"* after the order is placed becomes an add-on order linked to the first.
6. **Order summary on WhatsApp** after the call, in the retailer's language, as written proof of the order. Fewer disputes.
