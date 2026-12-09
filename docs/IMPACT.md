# Business impact (Deliverable D)

This document avoids invented uplift percentages. For each KPI the brief names, it gives:
- **what in the product moves it;**
- **the baseline we can read from the dataset;**
- **how a pilot would measure it.**

The prototype already records the fields each measurement needs: line `source`, disposition, tickets, languages and timings per call.

The cost model at the end is driven by assumptions. Every assumption is labelled, so Marico can replace it with its own numbers.

## Baselines from the dataset

| Fact (business date 20 Nov 2026) | Value |
|---|---|
| Retailers / callable today / blocked as do-not-call | 100 / 97 / 3 |
| Retailers past their usual ordering cycle | 21 |
| Products bought per outlet | 10 of 20 SKUs, so **50% assortment headroom** in every outlet |
| Cross-sell ideas that pass the score threshold | 100 retailers (51 trade-ups, e.g., 200 ml → 500 ml; 49 peer gaps) |
| Median typical order value / median last basket | ₹5,946 / ₹14,632 |
| Median value of the due products the agent suggests per retailer | ₹4,240 (up to 4 products; capped by stock) |
| Distributor-product pairs where demand exceeds stock | 125 of 200 (stock must be shared fairly) |
| Retailers preferring the 17:00–19:00 window | 40% |
| Languages | Hindi 30, Tamil 15, Gujarati 10, Marathi 10, Telugu 10, Kannada / Malayalam / Bengali / Odia / Assamese 5 each |

## KPI by KPI

| KPI | What in the product moves it | How a pilot measures it |
|---|---|---|
| **Retailer engagement** | The call is in the retailer's language and preferred window, and asks permission ("2 minutes?"). Due items come one at a time with a memory hook ("last time 7, 33 days ago, shall I send 9?"). The first "no" ends suggestions. Complaints become tickets with a human callback. Do-not-call is honoured instantly. | Connect rate in the preferred window, call length, opt-out rate, complaint-to-resolution time, share of retailers who take the next call |
| **Calling productivity** | One AI deployment handles any number of simultaneous calls, so the 17:00–19:00 peak (40% of retailers) needs no extra headcount. Only retailers with due, in-stock products are called. Human telecallers move to escalations and key accounts. | Connected calls per day per ₹ spent, share of peak-window demand served, human hours per escalation |
| **Order conversion (strike rate)** | Calls are ranked by sales at risk, and retailers with nothing deliverable are not called. Callbacks are kept at the agreed time. Order capture is low-effort ("haan, bhej do"), and the confirmation gate means no order is lost to a misunderstanding. | Orders / connected calls, by language and segment, vs a human-telecaller control group |
| **Average order value** | Due-item reminders the retailer would otherwise have to remember (median ₹4,240 of suggested due products per retailer). Quantities are anchored on the last order, nudged toward trend. One cross-sell trial. Fair-share caps keep orders fillable, so value isn't lost to short deliveries. | Order value, lines per order, and value from `suggested` and cross-sell lines vs `requested` lines |
| **Assortment penetration** | One scored cross-sell per call (trade-up or peer gap), in stock, with a reason the retailer can relate to ("6 of 10 similar outlets buy it"). It is offered once and never pushed. | Cross-sell acceptance rate, repeat purchase of trial SKUs on the next cycle, SKUs per outlet over 90 days |
| **Cost per order** | About ₹5–7 per connected call (below), with no idle time, no peak staffing and no attrition. Calling only due outlets raises conversion, which lowers cost per order further. | Total cost / confirmed orders, AI vs human |
| **Order accuracy** (not in the brief, but it decides adoption) | Products, pack sizes and quantities must come from the retailer. The full read-back plus an explicit yes is required, and the retailer's exact words are stored with the order. | Distributor-reported mismatches and returns per 100 orders (target ≥ 99% accurate) |
| **Market intelligence** (by-product) | Competitor offers, discount asks and demand signals become structured tickets from every call, including calls with no order. | Insights per 100 calls, and time from signal to sales action |

## Cost per call and per order (illustrative: replace the assumptions with Marico's numbers)

**AI cost per connected call, about 2.5 minutes:**

| Item | Basis | ₹ per call |
|---|---|---|
| Speech-to-text (Sarvam Saaras) | about ₹0.5 / min, list price | ≈ 1.2 |
| Text-to-speech (Sarvam Bulbul v4-flash) | ₹2 per 1,000 characters, about 1,000 characters spoken | ≈ 2.0 |
| Conversation model (gpt-oss-120b on Groq) | **measured:** about 28K tokens per call | ≈ 0.5 |
| Telephony | assumption: ₹0.6–1 per minute | ≈ 1.5 – 2.5 |
| **Total** | | **≈ ₹5 – 7** |

**Human telecaller, for comparison.** All three inputs are assumptions:
- ₹25,000 per month fully loaded;
- 22 working days;
- about 70 connected calls per day.

That gives about **₹16 per connected call**, before supervision, training and attrition.

**Cost per order = cost per connected call ÷ strike rate.** At the same 50% strike rate (an assumption), that is about **₹10–14 per order for the AI vs about ₹32 for a human**. The AI number improves further when the queue raises the strike rate.

**Scale levers** are in [ROADMAP.md](ROADMAP.md):
- self-hosted Indian speech models;
- cached fixed phrases;
- negotiated telephony rates.

## How we would prove it: pilot design

- **Pilot scope:** one distributor and one language (Hindi), about 500 outlets for 6–8 weeks.
- **Groups:** a matched split into AI-called, human-called and (where it's safe) not-called control groups.
- **Primary KPIs:** strike rate, order value, lines per order, order accuracy, opt-out rate.
- **Secondary KPIs:** cross-sell acceptance, assortment over 90 days, complaint resolution time, cost per order.
- **Gate to expand:** accuracy ≥ 99%, an opt-out rate no worse than human calling, and a strike rate within 5 points of human (or better) at lower cost per order.

## Positioning with the field force

The agent covers the long tail and the days between beat visits. It does not replace the salesman.
- **Credit:** orders are credited to the mapped distributor and salesman.
- **Escalations:** they go to that salesman, with the call context attached.
- **Insights:** market insights reach the same person.

Adoption by the sales team decides whether any of the numbers above happen. The agent has to be seen as extra coverage, not a threat.
