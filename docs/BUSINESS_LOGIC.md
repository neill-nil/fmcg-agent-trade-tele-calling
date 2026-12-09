# Business logic (Deliverable C)

Every rule here is deterministic, explainable in one sentence, and implemented in code. The conversation model receives the results; it does not decide them.
- **Recommendations and the call queue:** `gtagent/reco/engine.py`.
- **In-call rules:** `gtagent/domain/session.py`.
- **Tunable settings:** `gtagent/config.py`.

The purchase history is a snapshot: one row per retailer and SKU, with last quantity, previous quantity, average monthly quantity and days since the last order. All rules are built from these four numbers, the distributor's stock, and the retailer's preferences.

**Three numbers per product line:**

| Quantity | Formula | Meaning |
|---|---|---|
| Run-rate `r` | `avg_monthly / 30` | Units the shop sells per day |
| Cover days `c` | `last_qty / r` | How long the last order should have lasted |
| Due ratio `d` | `days_since / c` | ≥ 0.8 means the shop is close to running out, so the item is **due** |

## 1. When to call a retailer

- **Gates:**
  - Do-not-call retailers are never called. The flag works immediately, including when it is set during a call.
  - A retailer is called only if at least one due product is in stock at their mapped distributor. Calling about products we can't deliver wastes the retailer's time.
- **Priority score:**

  `Σ (d × r × billing price)` over due, in-stock products, × segment weight (High 1.3, Medium 1.0, Rural 0.9, Low 0.8), × 1.25 if the shop is past its usual ordering cycle (`Purchase_Frequency_Days`).

  In plain words: call first where the most sales are at risk of being lost to an empty shelf.
- **Callbacks:** a callback the retailer asked for goes to the top of the queue at its agreed time.
- **Timing:** the queue shows each retailer's preferred calling window. Placing calls inside it automatically is the dialer's job in production. The agent never schedules a callback outside 09:00–20:00.

**Today's queue (business date 20 Nov 2026):**
- 97 of 100 retailers are callable; 3 are blocked as do-not-call.
- 21 retailers are past their usual cycle.
- The top of the queue is **R027 Gupta Stores**: priority 3,330, four due products (Saffola Gold 5 L, Saffola Active 1 L, Nihar Naturals 500 ml, ...), overdue vs its usual cycle.

**Production additions:** don't call a retailer contacted in the last 3 days. Retry a no-answer in the next window, at most 3 times per cycle.

## 2. What products to recommend

- **Due products:** due (`d ≥ 0.8`) and in stock at the mapped distributor, ranked by sales value at risk (`d × r × price`). The top four go into the call brief.
- **Label check:** if the sales team's label says "Saffola Gold replenishment" *and* history agrees, Saffola Gold is moved up.
- **Out-of-stock due products are never offered.** If the retailer asks for one, they hear it honestly and get one in-stock alternative, searched in this order:
  - same product, another pack;
  - then same brand and category;
  - then same category;
  - nearest pack size first.

  Example: R059 asks for Parachute 500 ml, which is out of stock at D006 → offered Parachute 200 ml.

**How the agent uses them in the call.** This is the "make the retailer's life easy" part:
- **Suggesting:** once the retailer has nothing of their own pending, the agent suggests due products **one at a time**, with a memory hook. For example: *"Saffola Oats 1 kg पिछली बार 7 लिए थे, 33 दिन हो गए। इस बार 9 भेज दूँ?"* The retailer doesn't have to remember what they stock.
- **After their answer:**
  - "Yes" or a different number → the item is added, and the next due product is offered (at most 3 per call).
  - The **first "no"**, or skipping the suggestion to name their own products, **ends suggestions for the call**. The agent asks what they need instead.
  - Suggestions resume only if the retailer asks: *"aur kya suggest karoge?"*, *"मैं usually क्या मंगाता हूँ?"*.
- **"What do I usually take?"** is answered from their history, 2–3 products at a time, never the whole catalogue.
- **Enforced in code, not left to the prompt:** a code tracker records what was pitched and what the retailer answered, because models lose count and re-pitch.

## 3. How much to recommend

```
base       = round(last_qty × clamp(avg_monthly / last_qty, 0.8, 1.25))   # anchor on what they remember, nudge toward trend
base       = min(base, 1.5 × max(last_qty, prev_qty))                     # never far above their own history
fair_share = floor(avg_monthly × stock / total monthly demand of all retailers mapped to this distributor)  # only when stock is short
suggested  = min(base, fair_share, stock)
```

- **Why anchor on the last order:** it is what the retailer remembers and what a good salesman says. The trend adjustment is clamped to ±25%, so one unusual month can't swing the suggestion.
- **Why fair share:** for 125 of 200 distributor-product pairs, the mapped retailers' combined monthly demand is larger than the stock. If the first retailer called takes everything, the next ten get nothing. Fair share caps 218 of the 396 due-product suggestions in the dataset.

**Worked example: R003 Friends Provisions (Delhi, distributor D001).**

| Product | Last / prev / avg per month | Days since | Cover days | Due ratio | Stock | Suggested |
|---|---|---|---|---|---|---|
| Saffola Oats 1 kg | 7 / 8 / 10 | 33 | 21.0 | 1.57 | 43 | **9** (trend 10/7 = 1.43, clamped to 1.25 → 8.75 → 9) |
| Saffola Gold 1 L | 9 / 13 / 12 | 31 | 22.5 | 1.38 | 13 | **3** (trend says 11, but 13 units are shared across D001's retailers → fair share 3) |
| Parachute Advansed Jasmine 200 ml | 11 / 8 / 9 | 7 | 36.7 | 0.19 | 129 | not due, not suggested |

**Order value checks:**
- **Order value:** if the order exceeds the larger of 2.5 × the shop's typical order value or 1.5 × its last basket, the agent re-checks quantities in the read-back.
- **Single line:** a line above 3 × the retailer's highest historical quantity is re-confirmed before it's accepted. This catches "fifteen" heard as "fifty".

## 4. When to cross-sell

**What to offer.** Candidates are products the retailer has never bought and that are in stock at their distributor. Each candidate is scored:

| Signal | Score |
|---|---|
| Peer gap: share of the retailer's 10 most similar outlets (cosine similarity of their product-quantity mix; same outlet type and segment break ties) that buy it | 0 – 1 |
| Trade-up: they buy a smaller pack of the same product (e.g., 200 ml but not 500 ml) | + 0.25 |
| Brand is in their preferred brands | + 0.10 |
| Sales-team cross-sell label, **only if consistent with history** | + 0.40 |

- **Threshold:** the best candidate is used if it scores ≥ 0.35 (≥ 0.5 when the label says "no clear opportunity").
- **Trial quantity:** half the peers' median monthly quantity, at least 2, and never more than a fifth of the distributor's stock.
- **The label is not trusted blindly.** 21 of 100 labels contradict history; for example, retailers flagged for a Saffola Oats cross-sell already buy Oats.
- **Example (R003):** Parachute Hair Cream 100 g, trial 6, because *"6 of 10 similar outlets buy it; preferred brand"*.

**When to offer it** (decided in code):
- once per call;
- after the retailer's own items and before the read-back;
- never after a complaint or an escalation;
- still made once if the retailer declined a due-item suggestion, because it is a different kind of offer (something new, with a reason);
- presented as a normal paid trial order, never as free;
- a "no" is accepted at once.

## 5. When to escalate to a human

| Trigger | Action |
|---|---|
| The retailer asks for a person | Escalation ticket with a human callback, immediately and without persuasion |
| Complaint about a past order (wrong quantity, damaged, late, wrong item) | Apologise, open a complaint ticket with details, offer a callback from the sales team. Cross-sell is switched off for the rest of the call |
| Discount or scheme request | Discount-request ticket for the sales team. The agent cannot promise anything: no discount tool exists |
| Competitor offer or market news | Market-insight ticket (competitor, offer, product). Demand intelligence is a by-product of every call |
| "Don't call me again" | Do-not-call set immediately, apology, call ends. "Call me later" is a callback, not do-not-call |
| Wrong person or wrong shop | Apologise and end. Nothing about the retailer is disclosed |
| Busy | Callback at their time, converted to an absolute IST time within calling hours |
| Unclear speech | Ask them to repeat. Never guess a product or quantity |

- **Only real tickets:** a ticket is created only when the retailer's own words raised the issue, and once per type per call. Sales-team queues stay clean.
- **Routing:** in production, tickets go to the salesman or ASM mapped to the retailer's distributor.

## Order rules (what makes an order valid)

1. Identity is confirmed before anything about the retailer is used.
2. Every product line and pack size is one the retailer named, or a suggestion they accepted.
3. Every quantity is a number the retailer said, or our proposal they accepted. Box, peti and carton are converted only after the retailer says how many pieces.
4. Quantities never exceed the distributor's available stock (stock minus other calls' live reservations).
5. The full order is read back by code from the cart (every line and the ₹ total, in the retailer's language), once per change. It is placed only if the cart hasn't changed since that read-back **and** the retailer's reply is an explicit yes. Their exact words are stored with the order.
6. Each line is labelled `requested`, `suggested` or cross-sell, so the agent's incremental value can be measured.

## Settings the sales team can tune (`gtagent/config.py`)

| Setting | Value | Effect |
|---|---|---|
| `DUE_RATIO_THRESHOLD` | 0.8 | When a product counts as due |
| `TREND_CLAMP` | 0.8 – 1.25 | How far the suggestion may move from the last order |
| `MAX_SUGGEST_MULTIPLE` | 1.5 | Ceiling vs the retailer's own history |
| `MAX_REPLENISH_SUGGESTIONS` | 4 | Due products in the call brief (the agent suggests at most 3 per call) |
| `ANOMALY_QTY_MULTIPLE` | 3.0 | Re-confirm a line above 3 × the historical max |
| `ANOMALY_ORDER_VALUE_MULTIPLE` | 2.5 | Re-check an order above 2.5 × the typical value |
| `RESERVATION_TTL_MIN` | 15 | How long an unconfirmed cart holds stock |
| `CALLING_HOURS` | 09:00 – 20:00 | No callbacks outside these hours |
