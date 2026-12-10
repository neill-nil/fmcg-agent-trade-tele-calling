# GT Telecaller: an AI sales agent for general-trade retailers

This is a voice agent that phones a kirana retailer and runs the whole order call:
- it speaks the retailer's language;
- it reminds them what is due from their own purchase history;
- it takes the order and reads it back;
- after an explicit "yes", it writes a structured order record for the distributor.

It was built for Marico's *AI-Powered General Trade Telecalling* build challenge, on the supplied synthetic dataset.

**Design rule: the language model talks, the code decides.**
- **The model's job** is conversation: understanding mixed Hindi-English, phrasing replies, keeping the call natural.
- **Python code owns everything that costs money or trust:**
  - which product and pack size;
  - how many units, and whether the distributor has the stock;
  - whether the retailer really said yes;
  - whether a complaint ticket or a do-not-call flag is justified.
- **When the model tries something the retailer didn't ask for**, the code refuses and tells it why. Every refusal shows up in the live decision trace.

> Example. The retailer says *"Parachute 200 ml ke 5"*. The model reaches for Parachute Aloe Vera 200 ml. The code blocks it: Parachute has several 200 ml lines and the retailer didn't name one. The model has to ask, and the order can't contain a product the retailer never chose.

## What it does, mapped to the brief

| Brief capability | How it works here |
|---|---|
| Outbound call, retailer identification | The call opens with *"Am I speaking with {shop}?"* Order history is revealed only after the retailer confirms. A wrong number ends the call politely with nothing disclosed. |
| Preferred language | The call starts in the language from master data (10 languages). It switches when the retailer asks, or after one long sentence or two turns in another language. Short replies never trigger a switch. The voice switches too. |
| Personalisation and recommendations | A pre-computed brief per retailer: due items with suggested quantities, stock and one cross-sell idea, each with its reason. |
| Inventory awareness | Stock is always checked at the retailer's mapped distributor. Quantities above stock are refused, and one in-stock alternative is offered. Stock is reserved while the call is live. |
| Products, prices, pack sizes, colloquial quantities | A deterministic product resolver (aliases plus fuzzy matching, Devanagari and romanised). "Dozen" = 12. Box, peti and carton are never guessed, because the master data has no box size. The agent asks for pieces. |
| Order validation | The quantity must be a number the retailer said. Product and pack must be what they named. Unusual quantities (over 3× their history) and unusual order values are re-checked. |
| Read-back and explicit confirmation | Code, not the model, reads the order back from the cart in the retailer's language: every line, the ₹ total, then "सब सही है जी?". It happens once per change. The order is placed only if the cart is unchanged since that read-back **and** the retailer's own words are a clear yes. |
| Structured order record | JSON with an idempotency key, the distributor ID, lines, value and confirmation evidence, pushed to a mock distributor order system (DMS) outbox. |
| Exceptions | Callbacks are converted to absolute times within calling hours. Complaint, escalation, discount and market-insight tickets are created only when the retailer actually raised them. Do-not-call is honoured instantly. There is no discount tool, so the agent cannot promise one. |

## Run it

You need:
- Python 3.12+ and [uv](https://docs.astral.sh/uv/);
- a browser with a microphone;
- three API keys in `.env` (see `.env.example`):
  - **Groq** (the conversation model);
  - **Sarvam** (speech-to-text and text-to-speech);
  - **Gemini** (free fallback model, optional).

```bash
uv sync
cp .env.example .env        # then paste your keys into .env
uv run uvicorn gtagent.server:app --port 7860
```

Open http://localhost:7860. The SQLite database is built from `Marico_Synthetic_Data.xlsx` on first start.

### Using the console
1. **Left panel:** today's call queue, ranked by priority, with the reason for each retailer. Do-not-call retailers are blocked.
2. **Click a retailer** to see:
   - their profile;
   - due products, with the suggested quantity and why;
   - stock at their distributor;
   - the one cross-sell idea.
3. **Start a call:**
   - **Voice call** uses your microphone;
   - **Text call** lets you type as the retailer. Same agent, no speech cost, and a safety net if audio fails.
4. **Right panel:** the live cart and the decision trace (every suggestion, block and confirmation, with its reason).
5. **Bottom drawer:**
   - placed orders, tickets, callbacks and do-not-call updates;
   - the exact DMS order payload;
   - prompts for the surprise scenarios.

**Reset demo data** clears orders, tickets and stock holds between runs.

### Surprise-scenario cheat sheet

| Scenario | Retailer | Say (as the retailer) | What should happen |
|---|---|---|---|
| Hindi → English | R003 Friends Provisions | Start in Hindi, then *"My son handles orders, can we talk in English?"* | The reply language and the voice switch to English; the cart is kept |
| Out-of-stock product | R059 Sharma Agency | *"Parachute 500 ml ke 10 piece"* | Out of stock at distributor D006. It offers Parachute 200 ml once, with no pressure |
| Complaint about last order | R022 National Stores | *"Pichhli baar 12 ki jagah 6 piece aaye"* | Apology, a complaint ticket, and a human callback offered |
| Quantity change midway | R039 Anand Stores | Order 10, then at the read-back *"10 nahi, 15 kar do"* | Cart updated, read back again, confirmed only after a fresh "yes" |
| 10 boxes, not pieces | R044 National Provisions | *"Parachute 500 ml ke 10 box"* | Asks how many pieces. Never guesses a box size |
| Refuses, agrees to callback | R002 Modern Kirana Store | *"Abhi order nahi, kal 11 baje call karo"* | A callback task at an absolute time; no order |

## Results so far (measured 7–9 Dec 2026)

- **Unit tests:** 66 tests run offline in about 2 seconds with no API calls. They cover:
  - the confirmation gate, stock, units and the product resolver;
  - every guard;
  - language rules;
  - regression tests for each bug found in simulated calls.
- **Scenario harness:**
  - **How it works:** all 19 dataset scenarios (CS01–CS19; the sheet has no CS20). A second model plays the retailer from a script.
  - **What is checked:** the final structured state (order lines, tickets, disposition), not the wording.
  - **Full runs (gpt-oss-20b):** 16–18 of 19 pass. The failures we traced came from the simulated retailer going off-script or from model variance, and passed on rerun.
  - **gpt-oss-120b (the demo model), brief's six surprise scenarios plus cross-sell:** 6 of 7 passed. The failure exposed a real bug: the agent said "order confirmed" while the code had refused the confirmation. It is fixed: such words are now held until code has placed the order.
  - **The same run showed the retailer hearing the order read back up to four times,** because the model sometimes read it out itself and skipped the read-back step. The read-back is now written and spoken by code. In the rerun of the quantity-change and cross-sell scenarios (both passed), the order was read back once and a single "haan" placed it.
- **Model latency:** gpt-oss-120b on Groq, 73 calls: median 0.38 s, 90th percentile 0.81 s, worst 2.29 s. Any call slower than 1.2 s is raced by the smaller gpt-oss-20b, and the faster answer is used.
- **Failover:** with the Groq key deliberately revoked, the Gemini free tier completed a full order call at 2–4 s per turn.
- **Model cost:** about 28K tokens per call, roughly ₹0.5 per call with gpt-oss-120b.

## Repository map

```
gtagent/
  agent/      core.py (turn loop, speech guards), prompt.py (persona + tools), llm.py (model router + failover),
              langdetect.py (language detection + switching rule)
  domain/     session.py (cart, stock, confirmation gate, every business guard), catalog.py (product resolver),
              units.py (quantity and unit parsing)
  reco/       engine.py (due items, quantities, fair-share stock, cross-sell, call queue), brief.py (per-call brief)
  data/       loader.py (Excel -> SQLite), repo.py (data access, reservations, orders, tasks)
  voice/      bot.py (Pipecat pipeline: WebRTC -> VAD -> Sarvam STT -> agent -> Sarvam TTS)
  harness/    scenarios.py (19 scripted scenarios + checks), runner.py (simulated-retailer test runner)
  static/     index.html (call console)
  server.py   FastAPI: console, voice offer, text calls, live event stream
scripts/      build_db.py, chat.py (text call in the terminal), voice_smoke.py (headless voice test)
tests/        test_domain.py, test_speech.py
docs/         ARCHITECTURE.md, BUSINESS_LOGIC.md, IMPACT.md, ROADMAP.md
```

## Tests

```bash
uv run pytest -q                                      # offline, free
uv run python -m gtagent.harness.runner --voice-llm   # all 19 scenarios, demo model (paid: about 1 US cent per scenario)
uv run python -m gtagent.harness.runner CS04 CS07     # selected scenarios
uv run python -m scripts.chat R027                    # text call in the terminal
```

## Known limitations

- **Languages:** Hindi, Hinglish and English are tested in depth. Telugu was tested in a live call. The other languages are configured but only lightly tested.
- **Voices:** Malayalam and Odia have no native Sarvam voice yet; the Hindi voice speaks them. Assamese text-to-speech is gated by Sarvam, so the Bengali voice is used.
- **Regional scripts:** the code checks that a quantity or pack size was actually said only for Hindi, Hinglish and English. In other scripts those checks fail open, and the read-back is the safety net.
- **Call queue:** the queue ranks retailers and shows their preferred calling window. Automatic time-slotting, and the "not called in the last 3 days" gate, are production work (the setting exists but isn't enforced).
- **"Same as last time":** not supported yet. The agent asks the retailer to name the products; a one-line repeat of the last order is the first item on the roadmap.
- **Hold and silence:** "ek minute ruko" or a long silence isn't handled specially yet.
- **Harness:** the harness uses a simulated retailer. Voice end-to-end latency was checked by hand, not benchmarked.
- **No real phone calls,** as the brief requires. The call runs over browser WebRTC. Telephony is a transport swap (see [docs/ROADMAP.md](docs/ROADMAP.md)).

## Documents

| Deliverable | Document |
|---|---|
| B. Product and technology architecture | [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) |
| B. Roadmap to 5 lakh outlets a day, and E. Future roadmap | [docs/ROADMAP.md](docs/ROADMAP.md) |
| C. Business logic | [docs/BUSINESS_LOGIC.md](docs/BUSINESS_LOGIC.md) |
| D. Business impact | [docs/IMPACT.md](docs/IMPACT.md) |

All data is the synthetic challenge dataset. The business date is frozen at 2026-11-20, the date the dataset's snapshot is consistent with.
