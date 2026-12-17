"""
Shared fixtures. Every test runs offline against the synthetic market
simulator, in a temporary data directory.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# A small, fast subset of the universe for integration tests.
TEST_SYMBOLS = [
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "JPM", "JNJ", "XOM", "COST", "V", "LLY", "KO", "PG", "HD",
    "UNH", "PEP", "CSCO", "ORCL", "INTC", "AMD", "NFLX", "ADBE", "CRM", "TSLA", "AVGO", "PLTR", "BAC", "WMT", "CVX",
    "MRK", "ABBV", "TMO", "MCD", "NKE", "DIS", "QCOM", "TXN", "HON", "IBM",
]


@pytest.fixture(scope="session")
def ctx(tmp_path_factory):
    """App context in synthetic mode with ~40 stocks of history, the demo
    portfolio and a tiny trained LSTM."""
    data_dir = tmp_path_factory.mktemp("wealthly")
    os.environ["WEALTHLY_DATA_MODE"] = "synthetic"
    os.environ["WEALTHLY_DATA_DIR"] = str(data_dir)
    os.environ["WEALTHLY_BACKGROUND"] = "0"
    from backend.config import load_settings
    from backend.context import build_context
    from backend.ml import training
    from backend.services.providers import BENCHMARK_SYMBOLS
    from backend.services.seed import seed_demo

    c = build_context(load_settings())
    c.market.update_history(TEST_SYMBOLS + BENCHMARK_SYMBOLS)
    with c.factory() as db:
        seed_demo(db, c.portfolio, c.market)
    c.prefs.update({"demo_seeded": True})
    training.PROFILES["test"] = dict(max_symbols=None, lookback=20, stride=10, folds=2, max_epochs=2, patience=1,
                                     hidden1=16, hidden2=8, dense=8, seeds=1, max_train_samples=20_000)
    job = c.models.start_training("test")
    _wait(job)
    assert job.status == "succeeded", job.error
    yield c
    c.jobs.shutdown()


def _wait(job, timeout: float = 600):
    import time

    t0 = time.time()
    while job.status in ("queued", "running"):
        if time.time() - t0 > timeout:
            raise TimeoutError(job.message)
        time.sleep(0.2)


@pytest.fixture(scope="session")
def client(ctx):
    """FastAPI TestClient bound to the same context (no background tasks)."""
    from fastapi.testclient import TestClient

    from backend import main as main_mod

    real_build = main_mod.build_context
    main_mod.build_context = lambda settings: ctx
    try:
        app = main_mod.create_app(ctx.settings.with_overrides(start_background=True, start_scheduler=False))
    finally:
        main_mod.build_context = real_build
    with TestClient(app) as tc:
        yield tc
