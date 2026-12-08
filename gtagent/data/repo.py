"""Repository: typed access to master data (cached in memory) + runtime writes (SQLite).

In production this layer is replaced by DMS / MDM / CRM integrations; nothing above it
knows about SQLite.
"""
from __future__ import annotations

import json
import sqlite3
import threading
from dataclasses import dataclass, field
from datetime import datetime
from functools import cached_property
from pathlib import Path

from gtagent import config


@dataclass(frozen=True)
class Product:
    sku_id: str
    brand: str
    product_name: str
    pack_size: str
    category: str
    mrp: float
    price: float            # distributor billing price (used for order value)
    selling_unit: str
    moq: int

    @property
    def label(self) -> str:
        return f"{self.product_name} {self.pack_size}"

    @cached_property
    def pack_quantity(self) -> tuple[float, str]:
        """(amount, base_unit) e.g. ('500 ml') -> (500, 'ml'); '1 litre' -> (1000, 'ml')."""
        amount_s, unit = self.pack_size.split()
        amount = float(amount_s)
        unit = unit.lower()
        if unit in ("litre", "liter", "l", "ltr"):
            return amount * 1000, "ml"
        if unit == "kg":
            return amount * 1000, "g"
        return amount, unit


@dataclass(frozen=True)
class Retailer:
    retailer_id: str
    name: str
    city: str
    state: str
    language: str
    outlet_type: str
    segment: str
    distributor_id: str
    contact_id: str
    est_monthly_sales: float


@dataclass(frozen=True)
class Preference:
    retailer_id: str
    calling_window: str
    language: str
    preferred_brands: tuple[str, ...]
    purchase_frequency_days: int
    typical_order_value: float
    cross_sell_label: str
    do_not_call: bool


@dataclass(frozen=True)
class HistoryLine:
    retailer_id: str
    sku_id: str
    order_date: str
    last_qty: int
    prev_qty: int
    avg_monthly_qty: float
    days_since: int


@dataclass(frozen=True)
class StockRow:
    distributor_id: str
    sku_id: str
    stock: int
    status: str
    last_updated: str


class Repo:
    def __init__(self, db_path: Path = config.DB_PATH):
        if not Path(db_path).exists():
            from gtagent.data.loader import build_db
            build_db(db_path)
        self.db_path = Path(db_path)
        self._con = sqlite3.connect(self.db_path, check_same_thread=False, isolation_level=None)
        self._con.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        self._load_master()

    # ------------------------------------------------------------------ master data
    def _q(self, sql: str, args: tuple = ()) -> list[sqlite3.Row]:
        with self._lock:
            return list(self._con.execute(sql, args))

    def _load_master(self) -> None:
        self.products: dict[str, Product] = {
            r["sku_id"]: Product(
                sku_id=r["sku_id"], brand=r["brand"], product_name=r["product_name"],
                pack_size=r["pack_size"], category=r["category"], mrp=float(r["mrp_inr"]),
                price=float(r["distributor_billing_price_inr"]), selling_unit=r["selling_unit"],
                moq=int(r["moq_units"]),
            )
            for r in self._q("SELECT * FROM products ORDER BY sku_id")
        }
        self.retailers: dict[str, Retailer] = {
            r["retailer_id"]: Retailer(
                retailer_id=r["retailer_id"], name=r["retailer_name"], city=r["city"], state=r["state"],
                language=r["preferred_language"], outlet_type=r["outlet_type"], segment=r["retailer_segment"],
                distributor_id=r["distributor_id"], contact_id=r["synthetic_contact_id"],
                est_monthly_sales=float(r["estimated_monthly_sales_inr"]),
            )
            for r in self._q("SELECT * FROM retailers ORDER BY retailer_id")
        }
        self.preferences: dict[str, Preference] = {
            r["retailer_id"]: Preference(
                retailer_id=r["retailer_id"], calling_window=r["preferred_calling_window"],
                language=r["preferred_language"],
                preferred_brands=tuple(b.strip() for b in r["preferred_brands"].split(",") if b.strip()),
                purchase_frequency_days=int(r["purchase_frequency_days"]),
                typical_order_value=float(r["typical_order_value_inr"]),
                cross_sell_label=r["cross_sell_opportunity"],
                do_not_call=str(r["do_not_call_flag"]).strip().lower() == "yes",
            )
            for r in self._q("SELECT * FROM preferences")
        }
        self.history: dict[str, list[HistoryLine]] = {}
        for r in self._q("SELECT * FROM purchase_history ORDER BY retailer_id, sku_id"):
            self.history.setdefault(r["retailer_id"], []).append(HistoryLine(
                retailer_id=r["retailer_id"], sku_id=r["sku_id"], order_date=r["order_date"],
                last_qty=int(r["last_order_quantity_units"]), prev_qty=int(r["previous_order_quantity_units"]),
                avg_monthly_qty=float(r["average_monthly_quantity_units"]), days_since=int(r["days_since_last_order"]),
            ))
        self.stock: dict[tuple[str, str], StockRow] = {
            (r["distributor_id"], r["sku_id"]): StockRow(
                distributor_id=r["distributor_id"], sku_id=r["sku_id"], stock=int(r["available_stock_units"]),
                status=r["stock_status"], last_updated=r["last_updated"],
            )
            for r in self._q("SELECT * FROM inventory")
        }
        self.scenarios = [dict(r) for r in self._q("SELECT * FROM scenarios ORDER BY scenario_id")]

    def history_for(self, retailer_id: str) -> list[HistoryLine]:
        return self.history.get(retailer_id, [])

    def history_line(self, retailer_id: str, sku_id: str) -> HistoryLine | None:
        return next((h for h in self.history_for(retailer_id) if h.sku_id == sku_id), None)

    def retailers_of(self, distributor_id: str) -> list[Retailer]:
        return [r for r in self.retailers.values() if r.distributor_id == distributor_id]

    # ------------------------------------------------------------------ DNC (master flag + runtime updates)
    def is_dnc(self, retailer_id: str) -> bool:
        if self.preferences[retailer_id].do_not_call:
            return True
        return bool(self._q("SELECT 1 FROM dnc_updates WHERE retailer_id=?", (retailer_id,)))

    def add_dnc(self, retailer_id: str, call_id: str, reason: str) -> None:
        with self._lock:
            self._con.execute(
                "INSERT OR REPLACE INTO dnc_updates VALUES (?,?,?,?)",
                (retailer_id, call_id, reason, _now()),
            )

    # ------------------------------------------------------------------ reservations
    def reserved_by_others(self, distributor_id: str, sku_id: str, session_id: str) -> int:
        cutoff = _now_minus_minutes(config.RESERVATION_TTL_MIN)
        rows = self._q(
            """SELECT COALESCE(SUM(qty),0) AS q FROM reservations
               WHERE distributor_id=? AND sku_id=? AND session_id<>?
                 AND (status='committed' OR (status='held' AND created_at>=?))""",
            (distributor_id, sku_id, session_id, cutoff),
        )
        return int(rows[0]["q"])

    def hold(self, session_id: str, distributor_id: str, sku_id: str, qty: int) -> None:
        with self._lock:
            self._con.execute(
                """INSERT INTO reservations(session_id, distributor_id, sku_id, qty, status, created_at)
                   VALUES (?,?,?,?, 'held', ?)
                   ON CONFLICT(session_id, sku_id) DO UPDATE SET qty=excluded.qty, status='held',
                   created_at=excluded.created_at""",
                (session_id, distributor_id, sku_id, qty, _now()),
            )

    def release(self, session_id: str, sku_id: str | None = None) -> None:
        with self._lock:
            if sku_id:
                self._con.execute(
                    "UPDATE reservations SET status='released' WHERE session_id=? AND sku_id=? AND status='held'",
                    (session_id, sku_id),
                )
            else:
                self._con.execute(
                    "UPDATE reservations SET status='released' WHERE session_id=? AND status='held'", (session_id,)
                )

    def commit_reservations(self, session_id: str) -> None:
        with self._lock:
            self._con.execute(
                "UPDATE reservations SET status='committed' WHERE session_id=? AND status='held'", (session_id,)
            )

    # ------------------------------------------------------------------ orders / tasks / logs
    def save_order(self, record: dict) -> bool:
        """Idempotent insert. Returns False if this idempotency key was already stored."""
        with self._lock:
            try:
                self._con.execute(
                    "INSERT INTO orders VALUES (?,?,?,?,?,?,?,?,?)",
                    (record["order_id"], record["idempotency_key"], record["call_id"], record["retailer_id"],
                     record["distributor_id"], record["order_value_inr"], record["status"], record["created_at"],
                     json.dumps(record, ensure_ascii=False)),
                )
                return True
            except sqlite3.IntegrityError:
                return False

    def save_task(self, task: dict) -> None:
        with self._lock:
            self._con.execute(
                "INSERT OR REPLACE INTO tasks VALUES (?,?,?,?,?,?,?,?)",
                (task["task_id"], task["call_id"], task["retailer_id"], task["type"], task.get("status", "open"),
                 task.get("due_at"), task["created_at"], json.dumps(task, ensure_ascii=False)),
            )

    def open_callback(self, retailer_id: str) -> dict | None:
        rows = self._q(
            "SELECT payload FROM tasks WHERE retailer_id=? AND type='callback' AND status='open' ORDER BY due_at",
            (retailer_id,),
        )
        return json.loads(rows[0]["payload"]) if rows else None

    def save_call_log(self, log: dict) -> None:
        with self._lock:
            self._con.execute(
                "INSERT OR REPLACE INTO call_logs VALUES (?,?,?,?,?,?,?,?)",
                (log["call_id"], log["retailer_id"], log["started_at"], log.get("ended_at"), log.get("disposition"),
                 log.get("language_start"), json.dumps(log.get("languages_used", [])),
                 json.dumps(log, ensure_ascii=False, default=str)),
            )

    def last_call_at(self, retailer_id: str) -> str | None:
        rows = self._q("SELECT MAX(started_at) AS t FROM call_logs WHERE retailer_id=?", (retailer_id,))
        return rows[0]["t"] if rows and rows[0]["t"] else None

    def list_orders(self) -> list[dict]:
        return [json.loads(r["payload"]) for r in self._q("SELECT payload FROM orders ORDER BY created_at DESC")]

    def list_tasks(self) -> list[dict]:
        return [json.loads(r["payload"]) for r in self._q("SELECT payload FROM tasks ORDER BY created_at DESC")]

    def list_dnc_updates(self) -> list[dict]:
        return [dict(r) for r in self._q("SELECT * FROM dnc_updates ORDER BY created_at DESC")]


def _now() -> str:
    return datetime.now(config.IST).isoformat(timespec="seconds")


def _now_minus_minutes(m: int) -> str:
    from datetime import timedelta
    return (datetime.now(config.IST) - timedelta(minutes=m)).isoformat(timespec="seconds")
