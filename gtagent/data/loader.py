"""Excel -> SQLite loader.

Master data tables mirror the workbook sheets (snake_case columns). Runtime tables hold
everything the agent writes: reservations, orders, tasks (callbacks/complaints/escalations/
insights), DNC updates and call logs. Schema is deliberately Postgres-compatible.
"""
from __future__ import annotations

import re
import sqlite3
from pathlib import Path

import pandas as pd

from gtagent import config

SHEETS = {
    "Retailer_Master": "retailers",
    "Product_Master": "products",
    "Purchase_History": "purchase_history",
    "Distributor_Inventory": "inventory",
    "Retailer_Preferences": "preferences",
    "Call_Scenarios": "scenarios",
}

RUNTIME_SCHEMA = """
CREATE TABLE IF NOT EXISTS reservations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    distributor_id TEXT NOT NULL,
    sku_id TEXT NOT NULL,
    qty INTEGER NOT NULL,
    status TEXT NOT NULL,              -- held | committed | released
    created_at TEXT NOT NULL,
    UNIQUE(session_id, sku_id)
);
CREATE TABLE IF NOT EXISTS orders (
    order_id TEXT PRIMARY KEY,
    idempotency_key TEXT UNIQUE NOT NULL,
    call_id TEXT NOT NULL,
    retailer_id TEXT NOT NULL,
    distributor_id TEXT NOT NULL,
    order_value REAL NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    payload TEXT NOT NULL              -- full JSON order record
);
CREATE TABLE IF NOT EXISTS tasks (
    task_id TEXT PRIMARY KEY,
    call_id TEXT NOT NULL,
    retailer_id TEXT NOT NULL,
    type TEXT NOT NULL,                -- callback | complaint | escalation | market_insight
    status TEXT NOT NULL,
    due_at TEXT,
    created_at TEXT NOT NULL,
    payload TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS dnc_updates (
    retailer_id TEXT PRIMARY KEY,
    call_id TEXT,
    reason TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS call_logs (
    call_id TEXT PRIMARY KEY,
    retailer_id TEXT NOT NULL,
    started_at TEXT NOT NULL,
    ended_at TEXT,
    disposition TEXT,
    language_start TEXT,
    languages_used TEXT,
    payload TEXT                       -- transcript + trace + timings JSON
);
"""


def _snake(name: str) -> str:
    name = re.sub(r"[^0-9a-zA-Z]+", "_", name).strip("_")
    return name.lower()


def read_workbook(path: Path = config.EXCEL_PATH) -> dict[str, pd.DataFrame]:
    frames = pd.read_excel(path, sheet_name=None)
    out = {}
    for sheet, table in SHEETS.items():
        df = frames[sheet].copy()
        df.columns = [_snake(c) for c in df.columns]
        out[table] = df
    out["readme"] = frames.get("README")
    return out


def build_db(db_path: Path = config.DB_PATH, excel: Path = config.EXCEL_PATH, reset: bool = True) -> Path:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if reset and db_path.exists():
        db_path.unlink()
    frames = read_workbook(excel)
    con = sqlite3.connect(db_path)
    try:
        for table in SHEETS.values():
            df = frames[table]
            for col in df.columns:
                if "date" in col or col == "last_updated":
                    df[col] = pd.to_datetime(df[col]).dt.strftime("%Y-%m-%d")
            df.to_sql(table, con, index=False, if_exists="replace")
        con.executescript(RUNTIME_SCHEMA)
        con.commit()
    finally:
        con.close()
    return db_path


def reset_runtime(db_path: Path = config.DB_PATH) -> None:
    """Clear everything the agent has written (between demo runs / test runs)."""
    con = sqlite3.connect(db_path)
    try:
        for t in ("reservations", "orders", "tasks", "dnc_updates", "call_logs"):
            con.execute(f"DELETE FROM {t}")
        con.commit()
    finally:
        con.close()
