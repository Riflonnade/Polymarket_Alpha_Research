"""
config.py – Centralized configuration for the Polymarket pipeline.
All thresholds and paths live here; never hardcoded elsewhere.
"""

from pathlib import Path

import os

# ── Paths ────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent

def resolve_path(relative_path: str, default_root: Path = ROOT) -> Path:
    """Resolve paths dynamically, checking env vars, local root, or parent workspace fallback."""
    env_val = os.environ.get(relative_path.replace("/", "_").replace(".", "_").upper())
    if env_val:
        return Path(env_val)
    
    # Try repository root
    local_path = default_root / relative_path
    if local_path.exists():
        return local_path
        
    # Try parent workspace root
    parent_path = default_root.parent / relative_path
    if parent_path.exists():
        return parent_path
        
    return local_path

DB_PATH = resolve_path("Donnees_Brutes/polymarket_student_train_2025.sqlite3")
PARQUET_DIR = resolve_path("Donnees_Netoyees")
RESULTS_DIR = PARQUET_DIR

# Strategy and Stock Data Paths
DB_STOCKS_PATH = resolve_path("Donnees_Brutes/sp100_2025_1min_bars.sqlite3")
DB_QUOTES_PATH = resolve_path("Donnees_Brutes/sp100_2025_q4_1min_quotes_partial.sqlite3")
DIR_STRATEGIES = resolve_path("STRATEGIES")
DIR_FEATURES = resolve_path("Features")

# Parquet cache files
PARQUET_MARKET   = PARQUET_DIR / "market.parquet"
PARQUET_TOKEN    = PARQUET_DIR / "token_outcome.parquet"
PARQUET_BARS     = PARQUET_DIR / "trade_price_1m.parquet"
PARQUET_MTAG     = PARQUET_DIR / "market_tag.parquet"
PARQUET_FTAG     = PARQUET_DIR / "selected_filter_tag.parquet"

# ── Usability-funnel thresholds ───────────────────────────────────────────────
class FunnelConfig:
    # Step 1 – resolution: last close price must be outside this band to count as resolved
    RESOLUTION_YES_THRESHOLD: float = 0.95   # close_price >= this → YES resolved
    RESOLUTION_NO_THRESHOLD:  float = 0.05   # close_price <= this → NO  resolved

    # Step 2 – temporal validity
    MIN_DURATION_HOURS: float = 1.0          # market must last at least 1 h
    MAX_DURATION_DAYS:  float = 730.0        # sanity upper bound (2 years)

    # Step 3 – bet-type filter: keep only standard binary markets
    # Accepted outcome label pairs (case-insensitive)
    ACCEPTED_OUTCOME_PAIRS: tuple = (("yes", "no"), ("up", "down"))

    # Step 4 – semantic filter: keep only markets tagged with a TradFi-relevant bucket
    # These are the buckets from selected_filter_tag that map to real-world finance
    TRADFI_BUCKETS: tuple = (
        "banking", "commodities", "crypto_policy", "crypto_prices",
        "earnings", "equities", "macro_data", "macro_rates",
        "policy_geopolitics", "single_names",
    )

    # Step 5 – minimum activity
    MIN_TRADES: int = 300                    # total trade count across all bars

    # Step 6 – volume / liquidity (TradFi-grade: meaningful notional)
    MIN_VOLUME_USDC: float = 1_000.0        # cumulative notional USDC

    # Step 7 – price continuity (gap filter)
    MAX_GAP_HOURS: float = 24.0             # longest allowed silence between active bars

    # Step 7 – minimum active bars
    MIN_ACTIVE_BARS: int = 10               # bars where trades_count_1m > 0
    # API
    MISTRAL_API_KEY: str = os.environ.get("MISTRAL_API_KEY", "")
    MISTRAL_BASE_URL: str = os.environ.get("MISTRAL_BASE_URL", "https://api.mistral.ai/v1")
    MISTRAL_MODEL: str = os.environ.get("MISTRAL_MODEL", "mistral-large-latest")

# ── Logging ──────────────────────────────────────────────────────────────────
LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

# ── API ──────────────────────────────────────────────────────────────────────
MISTRAL_API_KEY = os.environ.get("MISTRAL_API_KEY", "")
MISTRAL_BASE_URL = os.environ.get("MISTRAL_BASE_URL", "https://api.mistral.ai/v1")
MISTRAL_MODEL = os.environ.get("MISTRAL_MODEL", "mistral-large-latest")
