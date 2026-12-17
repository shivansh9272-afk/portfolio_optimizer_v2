"""
prefs.py
--------
Typed access to user preferences stored in the `app_settings` table.

Values are JSON-encoded, merged over DEFAULT_PREFERENCES (so new defaults
appear automatically after an upgrade) and cached in memory; writes
invalidate the cache.
"""

from __future__ import annotations

import json
import threading

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from ..config import DEFAULT_PREFERENCES
from ..models import AppSetting

# Validation rules: key -> (type, min, max) or allowed values
_RULES: dict[str, tuple] = {
    "risk_free_mode": ("choice", ("auto", "manual")),
    "risk_free_rate": ("float", 0.0, 0.25),
    "equity_risk_premium": ("float", 0.0, 0.15),
    "india_risk_free_rate": ("float", 0.0, 0.2),
    "india_equity_risk_premium": ("float", 0.0, 0.2),
    "mf_plan": ("choice", ("direct", "regular")),
    "mf_universe": ("choice", ("equity", "equity_hybrid", "all")),
    "mf_auto_update": ("bool",),
    "max_weight": ("float", 0.02, 1.0),
    "sector_cap": ("float", 0.05, 1.0),
    "optimizer_top_n": ("int", 3, 60),
    "transaction_cost_bps": ("float", 0.0, 200.0),
    "streaming_enabled": ("bool",),
    "poll_seconds_open": ("int", 5, 600),
    "poll_seconds_closed": ("int", 30, 7200),
    "auto_dividends": ("bool",),
    "benchmark": ("choice", ("SPY", "QQQ", "DIA", "IWM")),
    "model_profile": ("choice", ("quick", "standard", "full")),
    "auto_update_data": ("bool",),
    "auto_retrain_days": ("int", 0, 365),
    "projection_paths": ("int", 500, 20000),
    "auto_train": ("bool",),
    "demo_seeded": ("bool",),
}


def validate(key: str, value):
    """Coerce + validate one preference; raises ValueError with a readable message."""
    if key not in DEFAULT_PREFERENCES:
        raise ValueError(f"Unknown setting '{key}'")
    rule = _RULES.get(key)
    if rule is None:
        return value
    kind = rule[0]
    if kind == "bool":
        if isinstance(value, str):
            return value.strip().lower() in ("1", "true", "yes", "on")
        return bool(value)
    if kind == "choice":
        if value not in rule[1]:
            raise ValueError(f"'{key}' must be one of {', '.join(rule[1])}")
        return value
    try:
        v = float(value) if kind == "float" else int(float(value))
    except (TypeError, ValueError):
        raise ValueError(f"'{key}' must be a number") from None
    lo, hi = rule[1], rule[2]
    if not (lo <= v <= hi):
        raise ValueError(f"'{key}' must be between {lo} and {hi}")
    return v


class Preferences:
    def __init__(self, session_factory: sessionmaker[Session]):
        self._factory = session_factory
        self._cache: dict | None = None
        self._lock = threading.Lock()

    def all(self) -> dict:
        with self._lock:
            if self._cache is None:
                merged = dict(DEFAULT_PREFERENCES)
                with self._factory() as db:
                    for row in db.scalars(select(AppSetting)):
                        if row.key in merged:
                            try:
                                merged[row.key] = json.loads(row.value)
                            except json.JSONDecodeError:
                                pass
                self._cache = merged
            return dict(self._cache)

    def get(self, key: str):
        return self.all().get(key, DEFAULT_PREFERENCES.get(key))

    def update(self, changes: dict) -> dict:
        clean = {k: validate(k, v) for k, v in changes.items()}
        with self._factory() as db:
            for k, v in clean.items():
                row = db.get(AppSetting, k)
                if row is None:
                    db.add(AppSetting(key=k, value=json.dumps(v)))
                else:
                    row.value = json.dumps(v)
            db.commit()
        with self._lock:
            self._cache = None
        return self.all()

    def reset(self) -> dict:
        with self._factory() as db:
            db.query(AppSetting).delete()
            db.commit()
        with self._lock:
            self._cache = None
        return self.all()
