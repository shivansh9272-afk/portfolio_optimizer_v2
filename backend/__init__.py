"""
Wealthly backend package.

Layers (top to bottom):
    api/       FastAPI routers  - HTTP + WebSocket endpoints the frontend calls
    services/  application logic - market data, live quotes, portfolio ledger, jobs
    ml/        quant + ML core   - features, LSTM, risk models, optimizer, backtests
    models.py  SQLAlchemy ORM    - the database schema
"""

__version__ = "2.0.0"

# Load SQLAlchemy before anything else: on Windows PCs where Smart App Control
# blocks its compiled speed-ups, this switches it to its pure-Python modules.
from ._compat import ensure_sqlalchemy as _ensure_sqlalchemy  # noqa: E402

try:
    _ensure_sqlalchemy()
except ImportError:          # not installed: reported by run.py's start-up check
    pass
