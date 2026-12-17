"""
model_service.py
----------------
Glue between the ML core (backend/ml) and the app:

* starts LSTM training as a background job and records it as a `model_runs` row
* turns raw LSTM scores into per-stock forecasts (beta, volatility,
  Grinold alpha) stored in `forecasts`
* re-scores the latest day with the saved model after each price update
* answers forecast / projection queries for the API
"""

from __future__ import annotations

import logging
import threading
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from sqlalchemy import delete, desc, select
from sqlalchemy.orm import Session, sessionmaker

from .._compat import torch_status, torch_unavailable_message
from ..database import session_scope, utcnow
from ..ml.expected_returns import (cross_sectional_z, decay_multiplier, estimate_betas, expected_returns,
                                   grinold_alpha)
from ..ml.features import HORIZON, market_log_returns
from ..ml.metrics import clean_json
from ..ml.projection import project_asset
from ..ml.risk_models import fit_garch11
from ..models import Forecast, ModelRun, Security
from . import regions
from .jobs import Job, JobManager
from .market_data import MarketDataService
from .universe import UniverseService

log = logging.getLogger(__name__)

TRAIN_COLUMNS = ("high", "low", "close", "volume", "dividend")


class ModelUnavailable(RuntimeError):
    """PyTorch can't be loaded on this PC, so the LSTM can't train or score."""


class ModelService:
    def __init__(self, settings, session_factory: sessionmaker[Session], market: MarketDataService,
                 prefs, jobs: JobManager, rf_provider: Callable[[], tuple[float, str]]):
        self.settings = settings
        self.factory = session_factory
        self.market = market
        self.prefs = prefs
        self.jobs = jobs
        self.rf_provider = rf_provider
        self._oos_cache: tuple[int, pd.DataFrame] | None = None
        self._lock = threading.Lock()

    # ------------------------------------------------------------- runs ----
    def close_interrupted_runs(self) -> int:
        """A run still marked "running" from an earlier session (the app was
        closed or the PC went to sleep mid-training) will never finish."""
        if self.jobs.active("train"):
            return 0
        with session_scope(self.factory) as db:
            stale = db.scalars(select(ModelRun).where(ModelRun.status.in_(("queued", "running")))).all()
            for r in stale:
                r.status, r.finished_at = "failed", utcnow()
                r.error = r.error or "Interrupted: the app was stopped before training finished."
            return len(stale)

    @staticmethod
    def latest_run(db: Session) -> ModelRun | None:
        return db.scalars(select(ModelRun).where(ModelRun.status == "succeeded")
                          .order_by(desc(ModelRun.finished_at)).limit(1)).first()

    def status(self, db: Session) -> dict:
        run = self.latest_run(db)
        active = self.jobs.active("train")
        runs = db.scalars(select(ModelRun).order_by(desc(ModelRun.created_at)).limit(10)).all()
        torch_ok, _ = torch_status()
        out = {
            "has_model": run is not None,
            "torch_available": torch_ok,
            "torch_error": torch_unavailable_message(),
            "training": active[0].to_dict() if active else None,
            "runs": [{"id": r.id, "status": r.status, "profile": r.profile,
                      "created_at": r.created_at.isoformat() + "Z" if r.created_at else None,
                      "finished_at": r.finished_at.isoformat() + "Z" if r.finished_at else None,
                      "n_symbols": r.n_symbols, "error": r.error,
                      "ic_mean": (r.metrics or {}).get("oos", {}).get("ic_mean") if r.metrics else None}
                     for r in runs],
        }
        if run is not None:
            m = run.metrics or {}
            age = (utcnow() - run.finished_at).days if run.finished_at else None
            out["latest"] = {
                "id": run.id, "profile": run.profile, "finished_at": run.finished_at.isoformat() + "Z",
                "age_days": age, "data_end": run.data_end.isoformat() if run.data_end else None,
                "n_symbols": run.n_symbols, "metrics": m,
            }
        return out

    # --------------------------------------------------------- training ----
    def _training_data(self, start: str | None = None) -> tuple[pd.DataFrame, pd.Series]:
        with self.factory() as db:
            symbols = UniverseService.members(db, "all")
        bars = self.market.load_long(symbols, start or self.settings.history_start, columns=TRAIN_COLUMNS)
        spy = self.market.load_long(["SPY"], start or self.settings.history_start, columns=("close", "dividend"))
        if bars.empty or spy.empty:
            raise RuntimeError("No price history yet - download market data first (Settings > Update data).")
        spy = spy.set_index("date")
        return bars, market_log_returns(spy["close"], spy["dividend"])

    def start_training(self, profile: str | None = None, then_profile: str | None = None) -> Job:
        """Train in the background. `then_profile` chains a second run after a
        successful first one (first start: a quick model for fast results,
        then the full-universe model replaces it when ready)."""
        from ..ml.training import PROFILES

        profile = profile or self.prefs.get("model_profile")
        if profile not in PROFILES:
            raise ValueError(f"profile must be one of {', '.join(PROFILES)}")
        if not torch_status()[0]:
            raise ModelUnavailable(torch_unavailable_message())

        def work(job: Job) -> dict:
            from ..ml.training import run_training

            with session_scope(self.factory) as db:
                run = ModelRun(status="running", profile=profile, started_at=utcnow())
                db.add(run)
                db.flush()
                run_id = run.id
            artifact_dir = self.settings.model_dir / f"run_{run_id:04d}"
            anchor: list[float] = []            # (time, progress) when model fitting began

            def progress(f: float, msg: str) -> None:
                # Overall time left, extrapolated from the fitting speed so far (loading
                # data and building features are fast, so they are left out of the rate).
                # Early stopping often skips epochs, so the real run tends to be shorter.
                frac = 0.03 + 0.95 * f
                now = time.time()
                if not anchor and frac >= 0.06:
                    anchor.extend((now, frac))
                eta = ""
                if anchor and frac - anchor[1] >= 0.03:
                    left = (now - anchor[0]) / (frac - anchor[1]) * (1 - frac)
                    eta = f" · about {max(1, round(left / 60))} min left"
                job.update(frac, msg + eta)

            try:
                job.update(0.01, "Loading price history from the database")
                bars, mkt = self._training_data()
                res = run_training(bars, mkt, profile, artifact_dir, progress=progress, stop=job.cancel_event)
                metrics = res["metrics"]
                job.update(0.99, "Saving forecasts")
                fc = self._build_forecasts(res["latest_scores"], metrics.get("ic_used", 0.0))
                with session_scope(self.factory) as db:
                    run = db.get(ModelRun, run_id)
                    run.status, run.finished_at = "succeeded", utcnow()
                    run.metrics, run.params = metrics, metrics.get("params")
                    run.artifact_dir = str(artifact_dir)
                    run.n_symbols = metrics.get("n_symbols")
                    run.n_train_samples = (metrics.get("final") or {}).get("train_samples")
                    run.data_end = date.fromisoformat(metrics["data_end"])
                    self._write_forecasts(db, run_id, fc)
                self._oos_cache = None
                oos = metrics.get("oos", {})
                return {"run_id": run_id, "ic_mean": oos.get("ic_mean"), "hit_rate": oos.get("hit_rate"),
                        "duration_sec": metrics.get("duration_sec")}
            except BaseException as exc:
                with session_scope(self.factory) as db:
                    run = db.get(ModelRun, run_id)
                    run.status = "cancelled" if job.cancel_event.is_set() else "failed"
                    run.error, run.finished_at = str(exc)[:2000], utcnow()
                raise

        def chain(job: Job) -> None:
            if job.status == "succeeded" and then_profile and then_profile != profile:
                self.start_training(then_profile)

        return self.jobs.submit("train", f"Train LSTM ({profile})", work, on_done=chain)

    # ----------------------------------------------------------- scoring ----
    def rescore(self) -> Job | None:
        """Score the newest data with the latest trained model (fast)."""
        if not torch_status()[0]:
            raise ModelUnavailable(torch_unavailable_message())
        with self.factory() as db:
            run = self.latest_run(db)
            if run is None or not run.artifact_dir:
                return None
            run_id, art, ic = run.id, Path(run.artifact_dir), (run.metrics or {}).get("ic_used", 0.0)

        def work(job: Job) -> dict:
            from ..ml.training import score_with_saved_model

            job.update(0.1, "Loading recent prices")
            start = (date.today() - timedelta(days=900)).isoformat()   # warm-up + lookback
            bars, mkt = self._training_data(start)
            job.update(0.4, "Scoring with the LSTM")
            scores = score_with_saved_model(bars, mkt, art / "model.pt")
            fc = self._build_forecasts(scores, ic)
            with session_scope(self.factory) as db:
                self._write_forecasts(db, run_id, fc)
            return {"run_id": run_id, "n": len(fc), "as_of": str(fc["as_of"].max()) if len(fc) else None}

        return self.jobs.submit("rescore", "Update forecasts", work)

    def _build_forecasts(self, scores: pd.DataFrame, ic: float) -> pd.DataFrame:
        """Raw scores -> z-scores, betas, volatilities and Grinold alpha."""
        scores = scores.dropna(subset=["score"]).drop_duplicates("symbol").set_index("symbol")
        syms = list(scores.index)
        start = (date.today() - timedelta(days=3 * 365)).isoformat()
        rets = self.market.daily_returns(syms + ["SPY"], start)
        betas = estimate_betas(rets.reindex(columns=syms), rets["SPY"], lookback=504)
        z = cross_sectional_z(scores["score"])
        out = pd.DataFrame({
            "as_of": pd.to_datetime(scores["as_of"]).dt.date,
            "score": scores["score"].astype(float),
            "z_score": z,
            "rank_pct": scores["score"].rank(pct=True),
            "beta": betas["beta"].reindex(syms),
            "vol_ann": betas["vol_ann"].reindex(syms),
            "resid_vol_ann": betas["resid_vol_ann"].reindex(syms),
        })
        out["alpha_h"] = grinold_alpha(out["z_score"], out["resid_vol_ann"], ic, HORIZON)
        return out.reset_index().rename(columns={"index": "symbol"})

    @staticmethod
    def _write_forecasts(db: Session, run_id: int, fc: pd.DataFrame) -> None:
        db.execute(delete(Forecast).where(Forecast.run_id == run_id))
        for r in fc.itertuples(index=False):
            def f(x):
                return float(x) if x is not None and np.isfinite(x) else None
            db.add(Forecast(run_id=run_id, symbol=r.symbol, as_of=r.as_of, horizon_days=HORIZON,
                            score=float(r.score), z_score=f(r.z_score) or 0.0, rank_pct=f(r.rank_pct) or 0.5,
                            beta=f(r.beta), vol_ann=f(r.vol_ann), resid_vol_ann=f(r.resid_vol_ann),
                            alpha_h=f(r.alpha_h) or 0.0))

    # ----------------------------------------------------------- queries ----
    def forecasts(self, db: Session, symbols: list[str] | None = None) -> pd.DataFrame:
        """Latest forecasts with expected returns under today's assumptions."""
        run = self.latest_run(db)
        cols = ["symbol", "as_of", "score", "z_score", "rank_pct", "beta", "vol_ann", "resid_vol_ann",
                "alpha_h", "prior", "alpha_ann", "mu", "alpha_1y", "mu_1y", "name", "sector"]
        if run is None:
            return pd.DataFrame(columns=cols)
        q = select(Forecast, Security.name, Security.sector).join(
            Security, Security.symbol == Forecast.symbol, isouter=True).where(Forecast.run_id == run.id)
        if symbols is not None:
            q = q.where(Forecast.symbol.in_([s.upper() for s in symbols]))
        rows = db.execute(q).all()
        if not rows:
            return pd.DataFrame(columns=cols)
        df = pd.DataFrame([{
            "symbol": f.symbol, "as_of": f.as_of, "score": f.score, "z_score": f.z_score, "rank_pct": f.rank_pct,
            "beta": f.beta if f.beta is not None else 1.0, "vol_ann": f.vol_ann, "resid_vol_ann": f.resid_vol_ann,
            "alpha_h": f.alpha_h or 0.0, "name": name, "sector": sector} for f, name, sector in rows])
        rf, _ = self.rf_provider()
        er = expected_returns(df.set_index("symbol")["beta"], df.set_index("symbol")["alpha_h"], rf,
                              self.prefs.get("equity_risk_premium"), HORIZON,
                              persistence=(run.metrics or {}).get("score_persistence"))
        df = df.set_index("symbol").join(er).reset_index()
        return df[cols]

    def forecast_for(self, db: Session, symbol: str) -> dict | None:
        df = self.forecasts(db, [symbol])
        if df.empty:
            return None
        return clean_json(df.iloc[0].to_dict() | {"as_of": str(df.iloc[0]["as_of"])})

    def top_picks(self, db: Session, index: str = "all", n: int = 10) -> dict:
        df = self.forecasts(db)
        if df.empty:
            return {"top": [], "bottom": []}
        members = set(UniverseService.members(db, index))
        df = df[df["symbol"].isin(members)].sort_values("score", ascending=False)
        keep = ["symbol", "name", "sector", "score", "z_score", "rank_pct", "mu", "alpha_ann", "mu_1y", "alpha_1y",
                "beta", "vol_ann"]
        return clean_json({"top": df.head(n)[keep].to_dict("records"),
                           "bottom": df.tail(n).iloc[::-1][keep].to_dict("records"),
                           "as_of": str(df["as_of"].max())})

    def persistence(self, db: Session) -> float:
        run = self.latest_run(db)
        return float((run.metrics or {}).get("score_persistence") or 0.0) if run else 0.0

    def ic_used(self, db: Session) -> float:
        run = self.latest_run(db)
        return float((run.metrics or {}).get("ic_used") or 0.0) if run else 0.0

    def oos_scores(self, db: Session) -> pd.DataFrame | None:
        from ..ml.training import load_oos_scores

        run = self.latest_run(db)
        if run is None or not run.artifact_dir:
            return None
        with self._lock:
            if self._oos_cache and self._oos_cache[0] == run.id:
                return self._oos_cache[1]
            df = load_oos_scores(Path(run.artifact_dir))
            self._oos_cache = (run.id, df)
            return df

    # ------------------------------------------------------- projections ----
    def project(self, db: Session, symbol: str, days: int, price0: float | None) -> dict:
        """Monte Carlo projection for one symbol (see ml/projection.py)."""
        symbol = symbol.upper()
        self.market.ensure_history(symbol)
        india = regions.is_india(symbol)
        bench = regions.benchmark_for(symbol)          # SPY, or the NIFTY 50 index for Indian symbols
        self.market.ensure_history(bench)
        start = (date.today() - timedelta(days=6 * 365)).isoformat()
        rets = self.market.daily_returns(list(dict.fromkeys([symbol, bench])), start)
        if symbol not in rets or rets[symbol].dropna().shape[0] < 60:
            raise ValueError(f"Not enough price history for {symbol}")
        r = rets[symbol].dropna()
        garch = fit_garch11(np.log1p(r))
        # the LSTM was trained on US stocks, so Indian stocks get the CAPM prior only
        fc = None if india else self.forecast_for(db, symbol)
        if fc is None:
            if bench in rets and bench != symbol:
                b = estimate_betas(rets[[symbol]], rets[bench], lookback=504)
                beta = float(b.loc[symbol, "beta"])
            else:
                beta = 1.0
            alpha_h, source = 0.0, "capm_only"
        else:
            beta, alpha_h, source = float(fc.get("beta") or 1.0), float(fc.get("alpha_h") or 0.0), "lstm"
        if india:
            rf, rf_src = float(self.prefs.get("india_risk_free_rate")), "India risk-free rate (Settings)"
            erp = float(self.prefs.get("india_equity_risk_premium"))
        else:
            rf, rf_src = self.rf_provider()
            erp = self.prefs.get("equity_risk_premium")
        if symbol.startswith("^") or symbol in ("SPY", "QQQ", "DIA", "IWM"):
            alpha_h = 0.0                         # no stock-selection view on the market itself
        mu_prior = rf + beta * erp
        if price0 is None:
            closes = self.market.last_two_closes([symbol])
            price0 = closes[symbol][0] if symbol in closes else float("nan")
        ex = regions.exchange_for(symbol)
        today = ex.today()
        dates = ex.trading_days_after(today, days)       # the symbol's own exchange calendar
        rho = self.persistence(db)
        proj = project_asset(price0, mu_prior, alpha_h, HORIZON, garch, days, dates,
                             n_paths=int(self.prefs.get("projection_paths")), alpha_decay=rho)
        proj["decomposition"] = {
            "risk_free": rf, "risk_free_source": rf_src, "beta": beta, "equity_risk_premium": erp,
            "market_premium": beta * erp, "alpha_horizon": alpha_h, "alpha_persistence": rho,
            "alpha_annualized": alpha_h * 252 / HORIZON, "expected_return_ann": mu_prior + alpha_h * 252 / HORIZON,
            "alpha_1y": alpha_h * decay_multiplier(rho), "expected_return_1y": mu_prior + alpha_h * decay_multiplier(rho),
            "source": source, "garch": garch.to_dict(),
            "benchmark": bench, "region": "IN" if india else "US", "currency": regions.currency_for(symbol),
            "lstm_covered": not india,
        }
        proj["forecast"] = fc
        # a little history for context on the chart
        hist = self.market.daily_bars(symbol, (today - timedelta(days=int(days * 1.5) + 10)).isoformat())
        proj["history"] = {"dates": [d.date().isoformat() for d in hist.index],
                           "close": np.round(hist["close"].to_numpy(dtype=float), 4).tolist()}
        return clean_json(proj)
