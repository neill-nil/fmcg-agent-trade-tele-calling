"""Central configuration. Values that would come from env/config service in production."""
from __future__ import annotations

import os
from datetime import date, datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

EXCEL_PATH = ROOT / "Marico_Synthetic_Data.xlsx"
DB_PATH = Path(os.getenv("GT_DB_PATH", ROOT / "data" / "marico.db"))
RUNS_DIR = ROOT / "runs"

IST = ZoneInfo("Asia/Kolkata")

# The synthetic data is a snapshot: every Order_Date + Days_Since_Last_Order == 2026-11-20
# and inventory Last_Updated == 2026-11-20. We freeze "today" to that date so all
# recency maths is consistent with the data.
BUSINESS_DATE = date(2026, 11, 20)


def business_now(clock: time | None = None) -> datetime:
    """'Now' on the frozen business date (wall-clock time of day, IST)."""
    t = clock or datetime.now(IST).time().replace(microsecond=0)
    return datetime.combine(BUSINESS_DATE, t, tzinfo=IST)


# --- Business-rule knobs (explainable, tunable by the sales team) ---
DUE_RATIO_THRESHOLD = 0.8          # SKU line is "due" when days_since >= 0.8 * cover days
TREND_CLAMP = (0.8, 1.25)          # suggested qty = last * clamp(avg/last)
MAX_SUGGEST_MULTIPLE = 1.5         # never suggest above 1.5 * max(last, prev)
ANOMALY_QTY_MULTIPLE = 3.0         # re-confirm if a line exceeds 3x historical max
ANOMALY_ORDER_VALUE_MULTIPLE = 2.5 # re-confirm if cart value exceeds 2.5x typical order value
MAX_REPLENISH_SUGGESTIONS = 4
RECENT_CALL_COOLDOWN_DAYS = 3
RESERVATION_TTL_MIN = 15
CALLING_HOURS = (time(9, 0), time(20, 0))

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
# Groq Developer (pay-as-you-go) tier: 250K TPM for gpt-oss-120b (free tier was 8K).
GROQ_TPM = int(os.getenv("GROQ_TPM", "250000"))
SARVAM_API_KEY = os.getenv("SARVAM_API_KEY", "")
