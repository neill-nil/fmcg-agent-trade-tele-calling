"""Renders the compact per-retailer call brief the LLM receives *after* identity verification.

Kept short (~250-350 tokens) because it is re-sent on every LLM turn.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from gtagent.domain.session import CallSession


def render_brief(s: "CallSession", callback: dict | None = None) -> str:
    r, pref, reco, repo = s.retailer, s.pref, s.reco, s.repo
    out = [
        f"{r.name} ({r.outlet_type}, {r.segment}), orders every ~{pref.purchase_frequency_days} days, "
        f"typical order ₹{pref.typical_order_value:,.0f}. Prefers: {', '.join(pref.preferred_brands)}.",
    ]
    if callback:
        out.append(f"Note: this is a scheduled callback ({callback.get('note') or 'retailer asked us to call back'}).")
    if reco.replenish:
        out.append("DUE NOW (sku | product | last order | suggested qty | distributor stock):")
        for l in reco.replenish:
            stock = "LOW" if l.stock <= 15 else "ok"
            extra = " (stock tight, don't push more)" if l.suggested_qty < l.last_qty and l.fair_share < l.last_qty else ""
            out.append(f"- {l.sku_id} | {l.label} | last {l.last_qty} {_unit(repo, l.sku_id)} {l.days_since} days ago | "
                       f"suggest {l.suggested_qty}{extra} | {stock} ({l.stock})")
    others = [l for l in reco.lines if l not in reco.replenish and l.stock > 0]
    if others:
        out.append("Also buys (not due yet): " + "; ".join(f"{l.sku_id} {l.label} (last {l.last_qty})" for l in others[:6]))
    if reco.out_of_stock_due:
        parts = []
        for l in reco.out_of_stock_due:
            alt = f", alternative {l.alternative} {repo.products[l.alternative].label}" if l.alternative else ""
            parts.append(f"{l.sku_id} {l.label}{alt}")
        out.append("OUT OF STOCK at distributor (don't offer; only if asked): " + "; ".join(parts))
    if reco.cross_sell:
        c = reco.cross_sell
        p = repo.products[c.sku_id]
        out.append(f"ONE cross-sell idea (after main order, only if positive): {c.sku_id} {c.label} at ₹{p.price:g}, "
                   f"trial {c.trial_qty} — why: {c.reason}.")
    else:
        out.append("No cross-sell for this shop; don't push extra products.")
    out.append("Prices are distributor billing prices per unit; use tool results for exact values.")
    return "\n".join(out)


def _unit(repo, sku_id: str) -> str:
    u = repo.products[sku_id].selling_unit
    return {"piece": "pcs", "sachet": "sachets"}.get(u, "packs")
