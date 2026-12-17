"""
config.py
---------
Central configuration, in two layers:

1. **Settings** (this dataclass) - static, process-wide values such as file
   paths, server host/port and the data mode. They are read once from
   environment variables (or the flags of ``run.py``) when the app starts.

2. **Preferences** (``DEFAULT_PREFERENCES``) - user-tunable values such as the
   risk-free rate or the maximum position weight. They live in the database
   (``app_settings`` table) so the Settings page can change them at runtime
   without a restart. See ``backend/services/prefs.py``.

Data modes
~~~~~~~~~~
* ``live``      - real market data from Yahoo Finance (history, batch quotes and
                  the real-time streaming WebSocket). This is the default.
* ``synthetic`` - an offline, deterministic market simulator with the same API.
                  Used by the test-suite and handy when you have no internet.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    data_mode: str = "live"                 # "live" | "synthetic"
    host: str = "127.0.0.1"
    port: int = 8000
    base_dir: Path = BASE_DIR
    data_dir: Path = BASE_DIR / "data"
    frontend_dir: Path = BASE_DIR / "frontend"
    history_start: str = "2010-01-01"       # first date of the training history
    start_background: bool = True           # start live quotes (+ scheduler) on app startup
    start_scheduler: bool = True            # data updates / auto-training (tests turn this off)
    log_level: str = "INFO"

    # ---- derived paths -------------------------------------------------
    @property
    def db_path(self) -> Path:
        # separate databases so simulated prices never mix with real ones
        return self.data_dir / ("wealthly_synthetic.db" if self.is_synthetic else "wealthly.db")

    @property
    def model_dir(self) -> Path:
        return self.data_dir / ("models_synthetic" if self.is_synthetic else "models")

    @property
    def snapshot_csv(self) -> Path:
        # Bundled fallback list of S&P 500 + NASDAQ-100 constituents
        # (used when Wikipedia can't be reached).
        return BASE_DIR / "data" / "universe_snapshot.csv"

    @property
    def is_synthetic(self) -> bool:
        return self.data_mode == "synthetic"

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.model_dir.mkdir(parents=True, exist_ok=True)

    def with_overrides(self, **kwargs) -> "Settings":
        return replace(self, **kwargs)


def load_settings() -> Settings:
    """Build Settings from environment variables (all optional)."""
    data_dir = Path(os.environ.get("WEALTHLY_DATA_DIR", BASE_DIR / "data"))
    mode = os.environ.get("WEALTHLY_DATA_MODE", "live").strip().lower()
    if mode not in ("live", "synthetic"):
        raise ValueError(f"WEALTHLY_DATA_MODE must be 'live' or 'synthetic', got {mode!r}")
    return Settings(
        data_mode=mode,
        host=os.environ.get("WEALTHLY_HOST", "127.0.0.1"),
        port=int(os.environ.get("WEALTHLY_PORT", "8000")),
        data_dir=data_dir,
        history_start=os.environ.get("WEALTHLY_HISTORY_START", "2010-01-01"),
        start_background=os.environ.get("WEALTHLY_BACKGROUND", "1") != "0",
        start_scheduler=os.environ.get("WEALTHLY_SCHEDULER", "1") != "0",
        log_level=os.environ.get("WEALTHLY_LOG_LEVEL", "INFO"),
    )


# ---------------------------------------------------------------------------
# User preferences (editable on the Settings page, persisted in the database)
# ---------------------------------------------------------------------------
DEFAULT_PREFERENCES: dict = {
    # Capital-market assumptions used by expected returns / projections
    "risk_free_mode": "auto",        # "auto" = live 13-week T-bill yield (^IRX); "manual" = value below
    "risk_free_rate": 0.04,          # annual, decimal
    "equity_risk_premium": 0.05,     # expected market return above cash (annual)
    # India (NIFTY 50 stocks, Indian mutual funds): used for projections and Sharpe ratios
    "india_risk_free_rate": 0.06,    # roughly the 91-day / 1-year government bill yield
    "india_equity_risk_premium": 0.07,
    # Indian mutual funds (AMFI data)
    "mf_plan": "direct",             # direct | regular plans (growth option)
    "mf_universe": "equity_hybrid",  # equity | equity_hybrid | all (adds debt funds)
    "mf_auto_update": True,          # fetch the day's NAVs from AMFI each evening
    # Optimizer constraints
    "max_weight": 0.20,              # max weight of a single stock
    "sector_cap": 0.40,              # max total weight of one GICS sector
    "optimizer_top_n": 25,           # "top model picks" universe size
    "transaction_cost_bps": 10,      # one-way cost used in backtests and rebalance previews
    # Live data
    "streaming_enabled": True,       # Yahoo real-time WebSocket (falls back to polling)
    "poll_seconds_open": 20,         # batch-quote refresh while the market is open
    "poll_seconds_closed": 300,      # ... and while it is closed
    # Portfolio accounting
    "auto_dividends": True,          # credit cash dividends automatically on ex-dates
    "benchmark": "SPY",
    # Model / data maintenance
    "model_profile": "standard",     # quick | standard | full   (see ml/training.py)
    "auto_update_data": True,        # download new daily bars after each close
    "auto_retrain_days": 30,         # retrain the LSTM when the model is older than N days (0 = never)
    "projection_paths": 5000,        # Monte Carlo paths per projection
    "auto_train": True,              # train the LSTM automatically after the first data download
    "demo_seeded": False,            # internal flag: demo portfolio already created once
}
