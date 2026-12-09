"""Recommendation engine + call scheduler.

Everything here is computed *before* the call (nightly batch in production) so the live
conversation only reads a compact brief: zero added latency, fully explainable.

Per SKU line (purchase-history snapshot):
    run-rate r      = avg_monthly / 30                      units/day
    cover days c    = last_qty / r                          how long the last order should last
    due ratio d     = days_since / c                        >= 0.8 -> due
    suggested qty   = last * clamp(avg/last, 0.8, 1.25)     anchored on what the retailer remembers
                      capped by fair-share of distributor stock and 1.5 x max(last, prev)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from gtagent import config
from gtagent.data.repo import Repo

SEGMENT_WEIGHT = {"High": 1.3, "Medium": 1.0, "Low": 0.8, "Rural / Semi-urban": 0.9}

LABEL_RULES = {
    # label -> (kind, SKU set the label refers to)
    "Parachute 200 ml to 500 ml trade-up": ("trade_up", {"P001"}),
    "Saffola Gold replenishment": ("replenish", {"P006", "P007"}),
    "Livon / Set Wet personal care cross-sell": ("cross_sell", {"P012", "P013", "P014", "P015"}),
    "Saffola Oats cross-sell": ("cross_sell", {"P009", "P010", "P011"}),
    "No clear opportunity": ("none", set()),
}


@dataclass
class LineReco:
    sku_id: str
    label: str
    last_qty: int
    prev_qty: int
    avg_monthly: float
    days_since: int
    run_rate: float
    cover_days: float
    due_ratio: float
    is_due: bool
    stock: int
    stock_status: str
    fair_share: int
    suggested_qty: int
    value_at_risk: float
    reason: str
    alternative: str | None = None


@dataclass
class CrossSell:
    sku_id: str
    label: str
    kind: str          # trade_up | peer_gap
    trial_qty: int
    score: float
    reason: str


@dataclass
class RetailerReco:
    retailer_id: str
    lines: list[LineReco]
    replenish: list[LineReco]
    out_of_stock_due: list[LineReco]
    cross_sell: CrossSell | None
    label_consistent: bool
    label_note: str
    typical_order_value: float
    order_value_ceiling: float
    priority: float = 0.0
    overdue: bool = False
    data_notes: list[str] = field(default_factory=list)


class RecoEngine:
    def __init__(self, repo: Repo):
        self.repo = repo
        self.sku_ids = sorted(repo.products)
        self._fair_share = self._compute_fair_share()
        self._vectors = self._retailer_vectors()

    # ------------------------------------------------------------------ helpers
    def _compute_fair_share(self) -> dict[tuple[str, str], float]:
        """Share of a distributor's stock of a SKU per unit of monthly demand across its retailers."""
        demand: dict[tuple[str, str], float] = {}
        for r in self.repo.retailers.values():
            for h in self.repo.history_for(r.retailer_id):
                demand[(r.distributor_id, h.sku_id)] = demand.get((r.distributor_id, h.sku_id), 0) + h.avg_monthly_qty
        ratio = {}
        for key, d in demand.items():
            stock = self.repo.stock[key].stock if key in self.repo.stock else 0
            ratio[key] = (stock / d) if d else 0.0
        return ratio

    def fair_share(self, retailer_id: str, sku_id: str, avg_monthly: float) -> int:
        dist = self.repo.retailers[retailer_id].distributor_id
        stock = self.repo.stock[(dist, sku_id)].stock
        if stock <= 0:
            return 0
        ratio = self._fair_share.get((dist, sku_id))
        if ratio is None or ratio >= 1:      # stock covers everyone's monthly demand -> no rationing
            return stock
        return max(1, math.floor(avg_monthly * ratio))

    def _retailer_vectors(self) -> dict[str, np.ndarray]:
        idx = {s: i for i, s in enumerate(self.sku_ids)}
        vecs = {}
        for rid in self.repo.retailers:
            v = np.zeros(len(self.sku_ids))
            for h in self.repo.history_for(rid):
                v[idx[h.sku_id]] = h.avg_monthly_qty
            n = np.linalg.norm(v)
            vecs[rid] = v / n if n else v
        return vecs

    def peers(self, retailer_id: str, k: int = 10) -> list[tuple[str, float]]:
        me = self.repo.retailers[retailer_id]
        v = self._vectors[retailer_id]
        sims = []
        for rid, other in self._vectors.items():
            if rid == retailer_id:
                continue
            s = float(v @ other)
            o = self.repo.retailers[rid]
            if o.outlet_type == me.outlet_type:
                s += 0.05
            if o.segment == me.segment:
                s += 0.05
            sims.append((rid, s))
        sims.sort(key=lambda x: -x[1])
        return sims[:k]

    def alternative_for(self, retailer_id: str, sku_id: str) -> str | None:
        """Nearest in-stock alternative: same product other pack > same brand+category > same category."""
        dist = self.repo.retailers[retailer_id].distributor_id
        p = self.repo.products[sku_id]

        def in_stock(s):
            return self.repo.stock[(dist, s)].stock > 0

        tiers = [
            [q for q in self.repo.products.values() if q.product_name == p.product_name and q.sku_id != sku_id],
            [q for q in self.repo.products.values() if q.brand == p.brand and q.category == p.category and q.sku_id != sku_id],
            [q for q in self.repo.products.values() if q.category == p.category and q.sku_id != sku_id],
        ]
        for tier in tiers:
            ok = [q for q in tier if in_stock(q.sku_id)]
            if ok:
                ok.sort(key=lambda q: abs(q.pack_quantity[0] - p.pack_quantity[0]))
                return ok[0].sku_id
        return None

    # ------------------------------------------------------------------ main
    def for_retailer(self, retailer_id: str) -> RetailerReco:
        repo = self.repo
        r = repo.retailers[retailer_id]
        pref = repo.preferences[retailer_id]
        lines: list[LineReco] = []
        for h in repo.history_for(retailer_id):
            p = repo.products[h.sku_id]
            st = repo.stock[(r.distributor_id, h.sku_id)]
            rr = h.avg_monthly_qty / 30
            cover = h.last_qty / rr if rr else float("inf")
            due = h.days_since / cover if cover else 0
            trend = min(max(h.avg_monthly_qty / h.last_qty, config.TREND_CLAMP[0]), config.TREND_CLAMP[1])
            base = max(1, round(h.last_qty * trend))
            base = min(base, math.floor(config.MAX_SUGGEST_MULTIPLE * max(h.last_qty, h.prev_qty)))
            fair = self.fair_share(retailer_id, h.sku_id, h.avg_monthly_qty)
            suggested = min(base, fair, st.stock)
            reason = (f"last {h.last_qty} (prev {h.prev_qty}), avg {h.avg_monthly_qty:g}/month, "
                      f"{h.days_since}d ago, due ratio {due:.2f}")
            if suggested < base and st.stock > 0:
                reason += f"; stock tight -> capped at fair share {suggested}"
            line = LineReco(
                sku_id=h.sku_id, label=p.label, last_qty=h.last_qty, prev_qty=h.prev_qty,
                avg_monthly=h.avg_monthly_qty, days_since=h.days_since, run_rate=rr, cover_days=cover,
                due_ratio=due, is_due=due >= config.DUE_RATIO_THRESHOLD, stock=st.stock,
                stock_status=st.status, fair_share=fair, suggested_qty=suggested,
                value_at_risk=due * rr * p.price, reason=reason,
            )
            if st.stock <= 0:
                line.alternative = self.alternative_for(retailer_id, h.sku_id)
            lines.append(line)

        kind, label_skus = LABEL_RULES.get(pref.cross_sell_label, ("none", set()))
        bought = {h.sku_id for h in repo.history_for(retailer_id)}
        label_consistent, label_note = self._label_check(kind, label_skus, bought)

        due_lines = [l for l in lines if l.is_due]
        # label "Saffola Gold replenishment" (when consistent) pushes Saffola Gold to the top
        def rank(l: LineReco):
            boost = 1.5 if (kind == "replenish" and label_consistent and l.sku_id in label_skus) else 1.0
            return -l.value_at_risk * boost
        replenish = sorted([l for l in due_lines if l.stock > 0 and l.suggested_qty > 0], key=rank)
        replenish = replenish[: config.MAX_REPLENISH_SUGGESTIONS]
        oos_due = [l for l in due_lines if l.stock <= 0]

        cross = self._cross_sell(retailer_id, bought, kind, label_skus, label_consistent)

        basket = sum(l.last_qty * repo.products[l.sku_id].price for l in lines)
        ceiling = max(pref.typical_order_value * config.ANOMALY_ORDER_VALUE_MULTIPLE, basket * 1.5)
        reco = RetailerReco(
            retailer_id=retailer_id, lines=lines, replenish=replenish, out_of_stock_due=oos_due,
            cross_sell=cross, label_consistent=label_consistent, label_note=label_note,
            typical_order_value=pref.typical_order_value,
            order_value_ceiling=round(ceiling),
        )
        min_days = min((l.days_since for l in lines), default=0)
        reco.overdue = min_days >= pref.purchase_frequency_days
        reco.priority = round(
            sum(l.value_at_risk for l in due_lines if l.stock > 0) * SEGMENT_WEIGHT.get(r.segment, 1.0)
            * (1.25 if reco.overdue else 1.0), 1)
        return reco

    def _label_check(self, kind: str, label_skus: set[str], bought: set[str]) -> tuple[bool, str]:
        if kind == "none":
            return True, "label says no clear opportunity"
        if kind == "trade_up":
            ok = "P002" in bought and "P001" not in bought
            return ok, ("consistent: buys 200 ml, not 500 ml" if ok else
                        "INCONSISTENT with history (already buys 500 ml or never buys 200 ml)")
        if kind == "replenish":
            ok = bool(label_skus & bought)
            return ok, ("consistent: buys Saffola Gold" if ok else "INCONSISTENT: never bought Saffola Gold")
        missing = label_skus - bought
        ok = bool(missing)
        return ok, (f"consistent: does not buy {', '.join(sorted(missing))}" if ok else
                    "INCONSISTENT: already buys every SKU in this cross-sell group")

    def _cross_sell(self, retailer_id: str, bought: set[str], kind: str, label_skus: set[str],
                    label_consistent: bool) -> CrossSell | None:
        repo = self.repo
        r = repo.retailers[retailer_id]
        pref = repo.preferences[retailer_id]
        peers = self.peers(retailer_id)
        total_sim = sum(max(s, 0) for _, s in peers) or 1.0
        options: list[CrossSell] = []

        for sku, p in repo.products.items():
            if sku in bought:
                continue
            stock = repo.stock[(r.distributor_id, sku)].stock
            if stock <= 0:
                continue
            buyers = [(rid, s) for rid, s in peers if repo.history_line(rid, sku)]
            peer_score = sum(max(s, 0) for _, s in buyers) / total_sim
            peer_qty = [repo.history_line(rid, sku).avg_monthly_qty for rid, _ in buyers]
            trial = max(2, round(0.5 * float(np.median(peer_qty)))) if peer_qty else 2
            trial = min(trial, max(1, stock // 5))
            # trade-up: buys a smaller pack of the same product line
            smaller = [repo.products[b] for b in bought
                       if repo.products[b].product_name == p.product_name
                       and repo.products[b].pack_quantity[0] < p.pack_quantity[0]]
            score = peer_score
            kind_here = "peer_gap"
            reason = f"{len(buyers)} of {len(peers)} similar outlets buy it"   # "7/10" came out as "7 में से 10"
            if smaller:
                kind_here = "trade_up"
                score += 0.25
                reason = f"buys {smaller[0].pack_size} but not {p.pack_size} (trade-up); {reason}"
            if p.brand in pref.preferred_brands:
                score += 0.1
                reason += "; preferred brand"
            if label_consistent and sku in label_skus and kind in ("trade_up", "cross_sell"):
                score += 0.4
                reason += "; matches sales-team cross-sell flag"
            options.append(CrossSell(sku, p.label, kind_here, trial, round(score, 3), reason))

        if not options:
            return None
        options.sort(key=lambda o: -o.score)
        best = options[0]
        threshold = 0.5 if kind == "none" else 0.35
        return best if best.score >= threshold else None

    # ------------------------------------------------------------------ scheduler
    def call_queue(self, now_hhmm: str | None = None) -> list[dict]:
        """Ranked call list for the business date, with gates and human-readable reasons."""
        out = []
        for rid, r in self.repo.retailers.items():
            pref = self.repo.preferences[rid]
            reco = self.for_retailer(rid)
            gate = None
            if self.repo.is_dnc(rid):
                gate = "Do-not-call"
            elif not reco.replenish:
                gate = "No due SKU in stock"
            cb = self.repo.open_callback(rid)
            due_skus = ", ".join(f"{l.label}" for l in reco.replenish[:3])
            reason = (f"{len(reco.replenish)} due SKUs ({due_skus})"
                      + ("; overdue vs usual cycle" if reco.overdue else "")
                      + (f"; cross-sell: {reco.cross_sell.label}" if reco.cross_sell else ""))
            out.append({
                "retailer_id": rid, "name": r.name, "city": r.city, "language": r.language,
                "segment": r.segment, "outlet_type": r.outlet_type, "distributor_id": r.distributor_id,
                "window": pref.calling_window, "priority": reco.priority if not gate else 0,
                "blocked": gate, "callback_due": cb["due_at"] if cb else None,
                "overdue": reco.overdue, "reason": gate or reason,
            })
        out.sort(key=lambda x: (x["blocked"] is not None, x["callback_due"] is None, -x["priority"]))
        return out
