"""
funds.py
--------
Indian mutual funds: keeps the scheme list and NAV history current and turns
them into everything the Funds pages show.

Pipeline (``FundsService.refresh``, run as the "funds" background job)
======================================================================
1. **Scheme list + latest NAVs** from AMFI's NAVAll.txt (every open-ended
   plan, ~14,000 rows).
2. **Universe** = growth option of the chosen plan type (Direct by default)
   in the equity, index, international, hybrid and solution categories
   (Settings -> Mutual funds can drop hybrids or add debt funds), that
   reported a NAV in the last month.
3. **NAV history since 2013** for each universe scheme from mfapi.in - only
   on the first run or after a gap; afterwards each day's NAV is appended
   from the AMFI file, so the daily update is a single download.
4. **Metrics** (fund_metrics.py): trailing returns 1M-10Y (total and
   annualised), year-by-year returns for the last 10 calendar years + YTD,
   risk, drawdowns, beta/alpha against the category's benchmark index,
   rolling returns, category ranks / quartiles / medians, and the
   Large vs Mid vs Small cap comparison.

Results are stored in ``mf_schemes.metrics`` and ``data/funds_summary.json``
so the API answers instantly; the heavy work happens once a day.

Benchmarks
----------
AMFI does not publish index values, so each benchmark index is represented
by the longest-running index fund that tracks it (e.g. a NIFTY 50 index
fund). That is a *total-return* series after a small index-fund fee - a
fairer yardstick than the price index, which ignores dividends.
"""

from __future__ import annotations

import json
import logging
import math
import re
import sqlite3
import threading
import time as _time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Callable, Iterator

import numpy as np
import pandas as pd
from sqlalchemy import select

from ..database import utcnow
from ..models import MFScheme
from . import fund_metrics as fm
from . import market_hours as mh
from .funds_data import HISTORY_START, AmfiProvider, FundDataProvider, SyntheticFundProvider, classify, universe_groups

log = logging.getLogger(__name__)

# Benchmark indices and the name pattern of index funds that track them.
BENCHMARK_PATTERNS: dict[str, str] = {
    "NIFTY 50": r"nifty\s*50(?!\s*\d|\d)",
    "NIFTY Midcap 150": r"mid\s*cap\s*150",
    "NIFTY Smallcap 250": r"small\s*cap\s*250",
    "NIFTY LargeMidcap 250": r"large\s*mid\s*cap\s*250",
    "NIFTY 500": r"nifty\s*500(?!\d)",
}
# index variants that are *not* the plain index (smart-beta, sector, etc.)
BENCHMARK_EXCLUDE = re.compile(r"equal|value|quality|alpha|low\s*vol|momentum|next|arbitrage|shariah|enhanced|multi\s*cap|"
                               r"dividend|esg|\b200\b|\betf\b|fof|fund of fund|bond|gilt|sdl|g-sec|psu|\bbank", re.I)
# category -> benchmark (first one available wins)
CATEGORY_BENCHMARK: dict[str, tuple[str, ...]] = {
    "Large Cap": ("NIFTY 50",),
    "Mid Cap": ("NIFTY Midcap 150", "NIFTY 500", "NIFTY 50"),
    "Small Cap": ("NIFTY Smallcap 250", "NIFTY 500", "NIFTY 50"),
    "Large & Mid Cap": ("NIFTY LargeMidcap 250", "NIFTY 500", "NIFTY 50"),
}
DEFAULT_EQUITY_BENCHMARK = ("NIFTY 500", "NIFTY 50")
CAPS = (("Large Cap", "Large cap"), ("Mid Cap", "Mid cap"), ("Small Cap", "Small cap"))
RANK_PERIODS = ("1Y", "3Y", "5Y", "10Y")
SORTS = {
    # key: (path into the row, descending?)
    "cagr_1y": (("cagr", "1Y"), True), "cagr_3y": (("cagr", "3Y"), True), "cagr_5y": (("cagr", "5Y"), True),
    "cagr_10y": (("cagr", "10Y"), True), "ret_6m": (("ret", "6M"), True), "ret_ytd": (("ret", "YTD"), True),
    "sharpe": (("sharpe",), True), "sortino": (("sortino",), True), "alpha": (("alpha",), True),
    "max_dd": (("max_dd",), True), "volatility": (("vol",), False),
}
DISCLAIMER = ("Past performance does not guarantee future returns. Mutual fund investments are subject to market "
              "risks. This is educational information, not investment advice - for advice on your situation, "
              "consult a SEBI-registered investment adviser.")


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def short_name(name: str) -> str:
    """'Parag Parikh Flexi Cap Fund - Direct Plan - Growth' -> 'Parag Parikh Flexi Cap Fund'."""
    head = re.split(r"\s*[-–(]\s*(?:direct|regular|growth|idcw|dividend|cumulative|plan\b)", name or "",
                    maxsplit=1, flags=re.I)[0].strip(" -")
    return head or name


def short_house(house: str | None) -> str | None:
    return re.sub(r"\s+mutual\s+fund\b", "", house, flags=re.I).strip() if house else house


def fmt_inr(v: float | None) -> str:
    """Indian-style rupee amount: Rs 25,900 / Rs 12.4 lakh / Rs 1.32 crore."""
    if v is None or not math.isfinite(v):
        return "-"
    if abs(v) >= 1e7:
        return f"₹{v / 1e7:.2f} crore"
    if abs(v) >= 1e5:
        return f"₹{v / 1e5:.2f} lakh"
    s = f"{abs(round(v)):d}"
    if len(s) > 3:
        head, tail = s[:-3], s[-3:]
        head = ",".join(re.findall(r"\d{1,2}", head[::-1]))[::-1]
        s = f"{head},{tail}"
    return ("-" if v < 0 else "") + "₹" + s


def pct(v: float | None, digits: int = 1, sign: bool = False) -> str:
    if v is None or not math.isfinite(v):
        return "-"
    return f"{v * 100:+.{digits}f}%" if sign else f"{v * 100:.{digits}f}%"


def _month(iso: str | None) -> str:
    """'2018-02-07' -> 'Feb 2018'."""
    try:
        return datetime.strptime(str(iso)[:10], "%Y-%m-%d").strftime("%b %Y")
    except ValueError:
        return str(iso)


def expected_nav_date(now: datetime | None = None) -> date:
    """The latest business day whose NAVs AMFI should have published
    (fund houses must upload them by 11 pm IST)."""
    now = (now or datetime.now(mh.IST)).astimezone(mh.IST)
    ex = mh.NSE_EXCHANGE
    if ex.is_trading_day(now.date()) and now.time() >= time(23, 0):
        return now.date()
    return ex.previous_trading_day(now.date())


def make_fund_provider(settings, market_provider) -> FundDataProvider:
    if settings.is_synthetic:
        return SyntheticFundProvider(market_provider)
    return AmfiProvider()


def _get(d: dict, path: tuple):
    for k in path:
        if not isinstance(d, dict):
            return None
        d = d.get(k)
    return d


def _rnd(obj, digits: int = 5):
    """Round floats (recursively) - keeps API payloads small."""
    if isinstance(obj, float):
        return round(obj, digits) if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _rnd(v, digits) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_rnd(v, digits) for v in obj]
    return obj


def _median(values) -> float | None:
    v = [x for x in values if x is not None and math.isfinite(x)]
    return float(np.median(v)) if v else None


# ---------------------------------------------------------------------------
class FundsService:
    def __init__(self, settings, factory, provider: FundDataProvider, prefs, jobs):
        self.settings = settings
        self.factory = factory
        self.provider = provider
        self.prefs = prefs
        self.jobs = jobs
        self.db_path = Path(settings.db_path)
        self.summary_path = Path(settings.data_dir) / (
            "funds_summary_synthetic.json" if settings.is_synthetic else "funds_summary.json")
        self._write_lock = threading.Lock()
        self._lock = threading.RLock()
        self._rows: list[dict] | None = None
        self._summary: dict | None = None
        self._composites: dict[str, pd.Series] = {}
        self.last_refresh: datetime | None = None
        self.last_attempt: float = 0.0
        self.last_error: str | None = None

    # ------------------------------------------------------------ storage --
    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=60)
        try:
            conn.execute("PRAGMA busy_timeout=60000")
            yield conn
        finally:
            conn.close()

    def store_history(self, code: int, s: pd.Series, replace: bool = True) -> int:
        s = s.dropna()
        s = s[s.index >= pd.Timestamp(HISTORY_START)]
        if s.empty:
            return 0
        rows = [(int(code), d, float(v)) for d, v in zip(s.index.strftime("%Y-%m-%d"), s.values)]
        with self._write_lock, self._conn() as conn:
            if replace:
                conn.execute("DELETE FROM mf_nav WHERE code = ?", (int(code),))
            conn.executemany("INSERT OR REPLACE INTO mf_nav (code, date, nav) VALUES (?,?,?)", rows)
            conn.execute("UPDATE mf_schemes SET history_from = (SELECT MIN(date) FROM mf_nav WHERE code = ?), "
                         "history_to = (SELECT MAX(date) FROM mf_nav WHERE code = ?) WHERE code = ?",
                         (int(code), int(code), int(code)))
            conn.commit()
        return len(rows)

    def load_nav(self, code: int) -> pd.Series:
        with self._conn() as conn:
            rows = conn.execute("SELECT date, nav FROM mf_nav WHERE code = ? ORDER BY date", (int(code),)).fetchall()
        if not rows:
            return pd.Series(dtype=float)
        return pd.Series([r[1] for r in rows], index=pd.DatetimeIndex([r[0] for r in rows]), dtype=float)

    def load_wide(self, codes: list[int]) -> pd.DataFrame:
        """NAVs of many schemes as one dates x codes frame."""
        frames = []
        with self._conn() as conn:
            for i in range(0, len(codes), 400):
                chunk = [int(c) for c in codes[i:i + 400]]
                q = f"SELECT code, date, nav FROM mf_nav WHERE code IN ({','.join('?' * len(chunk))})"
                frames.append(pd.DataFrame(conn.execute(q, chunk).fetchall(), columns=["code", "date", "nav"]))
        df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["code", "date", "nav"])
        if df.empty:
            return pd.DataFrame()
        df["date"] = pd.to_datetime(df["date"])
        return df.pivot(index="date", columns="code", values="nav").sort_index()

    # ------------------------------------------------------------- status --
    def counts(self) -> dict:
        with self._conn() as conn:
            total, universe, with_hist, as_of = conn.execute(
                "SELECT COUNT(*), SUM(in_universe), SUM(CASE WHEN in_universe AND history_to IS NOT NULL THEN 1 ELSE 0 END), "
                "MAX(CASE WHEN in_universe THEN nav_date END) FROM mf_schemes").fetchone()
        return {"schemes": int(total or 0), "universe": int(universe or 0), "with_history": int(with_hist or 0),
                "nav_date": as_of}

    def status(self) -> dict:
        c = self.counts()
        summary = self.summary()
        active = self.jobs.active("funds")
        return {**c, "provider": self.provider.name, "ready": bool(summary and self.rows()),
                "as_of": summary.get("as_of") if summary else None,
                "computed_at": summary.get("computed_at") if summary else None,
                "last_refresh": self.last_refresh.isoformat() if self.last_refresh else None,
                "error": self.last_error, "job": active[0].to_dict() if active else None,
                "plan": self.prefs.get("mf_plan"), "universe_setting": self.prefs.get("mf_universe"),
                "auto_update": bool(self.prefs.get("mf_auto_update")),
                "expected_nav_date": self.expected_nav_date().isoformat(), "stale": self.is_stale(),
                "disclaimer": DISCLAIMER,
                "sources": ([{"name": "AMFI NAV file (daily)", "url": "https://www.amfiindia.com/net-asset-value"},
                             {"name": "mfapi.in (NAV history)", "url": "https://www.mfapi.in/"}]
                            if self.provider.name == "amfi" else
                            [{"name": "Simulated funds (offline mode)", "url": None}])}

    def expected_nav_date(self) -> date:
        if isinstance(self.provider, SyntheticFundProvider):
            m = self.provider.market
            return m.days[m._anchor_idx()].date()
        return expected_nav_date()

    def is_stale(self) -> bool:
        nav_date = self.counts()["nav_date"]
        return nav_date is None or str(nav_date) < self.expected_nav_date().isoformat()

    # ------------------------------------------------------------ refresh --
    def start_refresh(self, full: bool = False, compute_only: bool = False, on_done: Callable | None = None):
        """Run `refresh` (or only `compute`) as the "funds" background job."""
        self.last_attempt = _time.time()
        if compute_only:
            def work(job):
                job.update(0.1, "Recomputing fund metrics")
                return {"as_of": self.compute().get("as_of")}
            return self.jobs.submit("funds", "Recompute mutual fund metrics", work, on_done=on_done)
        return self.jobs.submit("funds", "Update mutual fund NAVs", lambda job: self.refresh(job, full=full),
                                on_done=on_done)

    def refresh(self, job=None, full: bool = False) -> dict:
        """Steps 1-4 of the module docstring. `full` re-downloads every history."""
        t0 = _time.time()

        def prog(f: float, msg: str) -> None:
            if job is not None:
                job.update(f, msg)

        def cancelled() -> bool:
            return job is not None and job.cancel_event.is_set()

        self.last_error = None
        try:
            prog(0.01, "Downloading the AMFI scheme list")
            rows = self.provider.fetch_scheme_list()
            universe = self._store_schemes(rows)
            prog(0.06, f"{len(rows):,} schemes listed, {len(universe):,} tracked")
            need = self._append_latest(universe, full=full or getattr(self.provider, "name", "") == "synthetic")
            report = self._download_histories(need, prog, cancelled)
            if cancelled():
                return {"cancelled": True, **report}
            prog(0.92, "Computing returns, risk and rankings")
            summary = self.compute()
            self.last_refresh = datetime.now()
            report.update({"schemes": len(rows), "universe": len(universe), "as_of": summary.get("as_of"),
                           "seconds": round(_time.time() - t0, 1)})
            log.info("Mutual funds updated: %s", report)
            return report
        except Exception as exc:
            self.last_error = str(exc) if isinstance(exc, RuntimeError) else f"{type(exc).__name__}: {exc}"
            raise

    def _store_schemes(self, rows) -> dict[int, tuple]:
        """Upsert the scheme list; returns {code: (nav, nav_date, history_to)} of the universe."""
        plan = self.prefs.get("mf_plan")
        groups = universe_groups(self.prefs.get("mf_universe"))
        latest = max((r.nav_date for r in rows if r.nav_date), default=None)
        cutoff = latest - timedelta(days=30) if latest else None
        now = utcnow().isoformat(sep=" ")
        values = []
        for r in rows:
            c = classify(r.amfi_category, r.name)
            active = r.nav is not None and r.nav_date is not None and (cutoff is None or r.nav_date >= cutoff)
            in_uni = active and c["plan"] == plan and c["option"] == "growth" and c["group"] in groups
            values.append((r.code, r.name, r.fund_house, r.amfi_category, c["group"], c["sub_category"], c["plan"],
                           c["option"], r.isin_growth, r.isin_reinvest, r.nav,
                           r.nav_date.isoformat() if r.nav_date else None, int(in_uni), now))
        with self._write_lock, self._conn() as conn:
            conn.execute("UPDATE mf_schemes SET in_universe = 0")
            conn.executemany(
                'INSERT INTO mf_schemes (code, name, fund_house, amfi_category, "group", sub_category, plan, option, '
                "isin_growth, isin_reinvest, nav, nav_date, in_universe, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?) "
                'ON CONFLICT(code) DO UPDATE SET name=excluded.name, fund_house=excluded.fund_house, '
                'amfi_category=excluded.amfi_category, "group"=excluded."group", sub_category=excluded.sub_category, '
                "plan=excluded.plan, option=excluded.option, isin_growth=excluded.isin_growth, "
                "isin_reinvest=excluded.isin_reinvest, nav=COALESCE(excluded.nav, nav), "
                "nav_date=COALESCE(excluded.nav_date, nav_date), in_universe=excluded.in_universe, "
                "updated_at=excluded.updated_at", values)
            conn.commit()
            uni = conn.execute("SELECT code, nav, nav_date, history_to FROM mf_schemes WHERE in_universe = 1").fetchall()
        return {int(c): (nav, nd, ht) for c, nav, nd, ht in uni}

    def _append_latest(self, universe: dict[int, tuple], full: bool) -> list[int]:
        """Add each scheme's latest NAV to its stored history; returns the
        schemes whose history must be (re)downloaded."""
        need, rows = [], []
        for code, (nav, nav_date, hist_to) in universe.items():
            if full or hist_to is None or nav_date is None:
                need.append(code)
                continue
            gap = (date.fromisoformat(nav_date) - date.fromisoformat(hist_to)).days
            if gap > 10:
                need.append(code)                  # missed more than a week: fetch the whole history again
            elif gap >= 0 and nav:
                rows.append((code, nav_date, float(nav)))
        if rows:
            with self._write_lock, self._conn() as conn:
                conn.executemany("INSERT OR REPLACE INTO mf_nav (code, date, nav) VALUES (?,?,?)", rows)
                conn.executemany("UPDATE mf_schemes SET history_to = MAX(COALESCE(history_to, ''), ?) WHERE code = ?",
                                 [(d, c) for c, d, _ in rows])
                conn.commit()
        return need

    def _download_histories(self, codes: list[int], prog, cancelled) -> dict:
        report = {"downloaded": 0, "failed": 0, "rows": 0}
        if not codes:
            return report
        workers = 1 if self.provider.name == "synthetic" else 4
        done = 0

        def fetch(code: int):
            if cancelled():
                return code, None
            try:
                return code, self.provider.fetch_history(code)
            except Exception as exc:
                log.warning("NAV history for scheme %s failed: %s", code, exc)
                return code, None

        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="mfapi") as pool:
            futures = [pool.submit(fetch, c) for c in codes]
            for fut in as_completed(futures):
                code, s = fut.result()
                done += 1
                if s is not None and len(s):
                    report["rows"] += self.store_history(code, s, replace=True)
                    report["downloaded"] += 1
                else:
                    report["failed"] += 1
                if done % 10 == 0 or done == len(codes):
                    prog(0.06 + 0.86 * done / len(codes), f"NAV history: {done:,} / {len(codes):,} schemes")
        return report

    # ------------------------------------------------------------ metrics --
    def _pick_benchmarks(self, info: dict, series: dict) -> dict:
        """benchmark name -> {"code", "name", "since", "series"}: the longest-running
        index fund that tracks each benchmark index."""
        out = {}
        for key, pattern in BENCHMARK_PATTERNS.items():
            best = None
            for code, sc in info.items():
                if sc["group"] != "Index" or code not in series:
                    continue
                n = short_name(sc["name"])
                if not re.search(pattern, n, re.I) or BENCHMARK_EXCLUDE.search(n):
                    continue
                s = series[code]
                cand = (s.index[0], -len(s), code)
                if best is None or cand < best[0]:
                    best = (cand, code)
            if best:
                code = best[1]
                out[key] = {"code": code, "name": short_name(info[code]["name"]), "series": series[code],
                            "since": fm._d(series[code].index[0])}
        return out

    @staticmethod
    def _benchmark_for(sc: dict, benches: dict) -> str | None:
        group, sub = sc["group"], sc["sub_category"]
        if group == "Index":
            n = short_name(sc["name"])
            for key, pattern in BENCHMARK_PATTERNS.items():
                if re.search(pattern, n, re.I) and not BENCHMARK_EXCLUDE.search(n) and key in benches:
                    return key
            return None
        if group == "Equity":
            choices = CATEGORY_BENCHMARK.get(sub, DEFAULT_EQUITY_BENCHMARK)
        elif group in ("Hybrid", "Solution"):
            choices = ("NIFTY 50",)
        else:
            return None
        return next((k for k in choices if k in benches), None)

    def compute(self) -> dict:
        """Metrics for every universe scheme + category stats + cap comparison."""
        rf = float(self.prefs.get("india_risk_free_rate"))
        with self._conn() as conn:
            rows = conn.execute('SELECT code, name, fund_house, "group", sub_category FROM mf_schemes '
                                "WHERE in_universe = 1 AND history_to IS NOT NULL").fetchall()
        info = {int(c): {"name": n, "house": h, "group": g, "sub_category": s} for c, n, h, g, s in rows}
        wide = self.load_wide(list(info))
        series: dict[int, pd.Series] = {}
        for code in info:
            if code in wide.columns:
                s = fm.clean_nav(wide[code].dropna())
                if len(s) >= 20:
                    series[code] = s
        if not series:
            raise RuntimeError("no NAV history available yet")
        as_of = max(s.index[-1] for s in series.values())
        years = fm.last_n_years(as_of, 10)
        benches = self._pick_benchmarks(info, series)
        bench_roll = {k: fm.rolling_cagr(b["series"], 3) for k, b in benches.items()}
        metrics: dict[int, dict] = {}
        for code, s in series.items():
            sc = info[code]
            tr = fm.trailing_returns(s)
            m = {"as_of": fm._d(s.index[-1]), "since": tr["MAX"]["since"], "age": tr["MAX"]["years"],
                 "ret": {k: v["total"] for k, v in tr.items() if v},
                 "cagr": {k: v["cagr"] for k, v in tr.items() if v and v.get("cagr") is not None},
                 "years": {str(y): r for y, r in fm.calendar_returns(s, years).items()},
                 "risk": fm.risk_stats(s, rf), "dd": fm.drawdown_stats(s, 10),
                 "stale": bool(s.index[-1] < as_of - pd.Timedelta(days=14))}
            bkey = self._benchmark_for(sc, benches)
            m["bench"] = bkey
            if bkey and benches[bkey]["code"] != code:
                m["rel"] = fm.relative_stats(s, benches[bkey]["series"], rf)
            m["roll3"] = fm.rolling_summary(fm.rolling_cagr(s, 3), bench_roll.get(bkey))
            metrics[code] = self._clean_json(m)

        # ranks / quartiles within each category (stale schemes are not ranked)
        cats: dict[str, list[int]] = {}
        for code in metrics:
            if not metrics[code]["stale"]:
                cats.setdefault(info[code]["sub_category"] or "Other", []).append(code)
        for codes in cats.values():
            for p in RANK_PERIODS:
                vals = [(metrics[c]["cagr"].get(p), c) for c in codes if metrics[c]["cagr"].get(p) is not None]
                vals.sort(key=lambda t: -t[0])
                n = len(vals)
                for i, (_, c) in enumerate(vals):
                    metrics[c].setdefault("rank", {})[p] = [i + 1, n]
                    metrics[c].setdefault("quartile", {})[p] = min(4, int(4 * i / n) + 1)
        with self._write_lock, self._conn() as conn:
            conn.execute("UPDATE mf_schemes SET metrics = NULL WHERE in_universe = 0")
            conn.executemany("UPDATE mf_schemes SET metrics = ? WHERE code = ?",
                             [(json.dumps(m), c) for c, m in metrics.items()])
            conn.commit()

        categories = {}
        for sub, codes in cats.items():
            ms = [metrics[c] for c in codes]
            group = info[codes[0]]["group"]
            categories[sub] = {
                "group": group, "n": len(codes),
                "benchmark": None if group == "Index" else self._benchmark_for(info[codes[0]], benches),
                "median": {"ret": {p: _median(m["ret"].get(p) for m in ms) for p in ("1M", "3M", "6M", "YTD", "1Y", "3Y", "5Y", "7Y", "10Y")},
                           "cagr": {p: _median(m["cagr"].get(p) for m in ms) for p in ("1Y", "3Y", "5Y", "7Y", "10Y")},
                           "years": {str(y): _median(m["years"].get(str(y)) for m in ms) for y in years},
                           "volatility": _median(m["risk"].get("volatility") for m in ms),
                           "sharpe": _median(m["risk"].get("sharpe") for m in ms),
                           "max_drawdown": _median(m["dd"].get("max_drawdown") for m in ms)},
            }
        summary = {
            "as_of": fm._d(as_of), "computed_at": datetime.now().isoformat(timespec="seconds"),
            "provider": self.provider.name, "rf": rf, "years": years, "n_funds": len(metrics),
            "benchmarks": {k: {"code": b["code"], "name": b["name"], "since": b["since"]} for k, b in benches.items()},
            "categories": categories,
        }
        composites: dict[str, pd.Series] = {}
        summary["compare"] = self._compare_caps(info, series, metrics, years, as_of, rf, benches, composites)
        with self._lock:
            self._summary = summary
            self._rows = None
            self._composites = composites
        try:
            self.summary_path.write_text(json.dumps(summary, default=str), encoding="utf-8")
        except OSError:
            log.exception("could not save %s", self.summary_path)
        return summary

    @staticmethod
    def _clean_json(obj):
        """NaN/inf -> None, numpy -> Python, recursively."""
        if isinstance(obj, dict):
            return {str(k): FundsService._clean_json(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [FundsService._clean_json(v) for v in obj]
        if isinstance(obj, (bool, np.bool_)):
            return bool(obj)
        if isinstance(obj, (int, np.integer)):
            return int(obj)
        if isinstance(obj, (float, np.floating)):
            return float(obj) if math.isfinite(obj) else None
        return obj

    # ------------------------------------------------- large / mid / small --
    def _compare_caps(self, info, series, metrics, years, as_of, rf, benches, composites) -> dict:
        """The Large vs Mid vs Small cap comparison: how the typical fund in
        each category did over 1-10 years, year by year, how deep its falls
        were, how often holding it lost money, and what a SIP became."""
        start10 = as_of - pd.DateOffset(years=10)
        caps = []
        for sub, label in CAPS:
            codes = [c for c in series if info[c]["group"] == "Equity" and info[c]["sub_category"] == sub
                     and not metrics[c]["stale"]]
            if len(codes) < 3:
                continue
            ms = [metrics[c] for c in codes]
            comp = fm.composite(pd.concat({c: series[c] for c in codes}, axis=1, sort=True))
            composites[sub] = comp
            win = comp[comp.index >= comp.index[max(int(comp.index.searchsorted(start10, side="right")) - 1, 0)]]
            base = float(win.iloc[0])
            me = fm.month_end(win)
            me = me[me.index > win.index[0]]
            # Rs 10,000 on the start date, then every month end, ending on the latest NAV date
            growth = [[fm._d(win.index[0]), 10000.0]] + [[fm._d(d), round(10000.0 * v / base, 1)] for d, v in me.items()]
            sip10 = fm.sip(comp, 10000, 10) or fm.sip(comp, 10000, 5)
            atr = fm.trailing_returns(comp)

            def spread(p: str):
                vals = sorted(((m["cagr"].get(p), c) for c, m in zip(codes, ms) if m["cagr"].get(p) is not None),
                              key=lambda t: t[0])
                if not vals:
                    return None
                return {"n": len(vals), "worst": vals[0][0], "best": vals[-1][0],
                        "worst_fund": short_name(info[vals[0][1]]["name"]),
                        "best_fund": short_name(info[vals[-1][1]]["name"]),
                        "p25": float(np.percentile([v for v, _ in vals], 25)),
                        "p75": float(np.percentile([v for v, _ in vals], 75))}

            top_key = "5Y" if sum(1 for m in ms if m["cagr"].get("5Y") is not None) >= 5 else "3Y"
            top = sorted((c for c in codes if metrics[c]["cagr"].get(top_key) is not None),
                         key=lambda c: -metrics[c]["cagr"][top_key])[:5]
            caps.append({
                "key": sub, "label": label, "n_funds": len(codes),
                "benchmark": self._benchmark_for(info[codes[0]], benches),
                "median": {"cagr": {p: _median(m["cagr"].get(p) for m in ms) for p in ("1Y", "3Y", "5Y", "7Y", "10Y")},
                           "ret": {p: _median(m["ret"].get(p) for m in ms) for p in ("6M", "YTD", "1Y", "3Y", "5Y", "10Y")},
                           "years": {str(y): _median(m["years"].get(str(y)) for m in ms) for y in years},
                           "volatility": _median(m["risk"].get("volatility") for m in ms),
                           "sharpe": _median(m["risk"].get("sharpe") for m in ms),
                           "max_drawdown": _median(m["dd"].get("max_drawdown") for m in ms)},
                "spread": {p: spread(p) for p in ("1Y", "3Y", "5Y", "10Y")},
                "average": {"since": fm._d(comp.index[0]),
                            "cagr": {p: (atr.get(p) or {}).get("cagr") for p in ("1Y", "3Y", "5Y", "7Y", "10Y")},
                            "ret": {p: (atr.get(p) or {}).get("total") for p in ("6M", "YTD", "1Y", "3Y", "5Y", "7Y", "10Y")},
                            "years": {str(y): r for y, r in fm.calendar_returns(comp, years).items()},
                            "risk": fm.risk_stats(comp, rf, years=10),
                            "drawdown": fm.drawdown_stats(comp, 10), "holding": fm.holding_periods(comp),
                            "growth": growth,
                            "sip": {k: v for k, v in (sip10 or {}).items() if k != "path"} if sip10 else None},
                "top": [{"code": c, "name": short_name(info[c]["name"]), "house": short_house(info[c]["house"]),
                         "cagr": metrics[c]["cagr"].get(top_key), "cagr_10y": metrics[c]["cagr"].get("10Y"),
                         "max_dd": metrics[c]["dd"].get("max_drawdown")} for c in top],
                "top_period": top_key,
            })
        out = {"caps": self._clean_json(caps), "years": years, "as_of": fm._d(as_of), "disclaimer": DISCLAIMER}
        out["insights"] = self._insights(caps, years)
        out["guide"] = CAP_GUIDE
        out["method"] = ("'Category average' = an equal-weighted portfolio of all the category's funds (direct plans, "
                         "growth option), rebalanced daily - used for the headline numbers, the growth chart, the "
                         "year-by-year returns, falls, holding periods and the SIP. 'Typical fund' (By period) = the "
                         "median fund, with the range from the worst to the best fund. Only funds that exist today "
                         "are included, so history looks a little better than it was (survivorship bias). Returns "
                         "are after fund expenses, before tax and exit loads.")
        return out

    @staticmethod
    def _insights(caps: list[dict], years: list[int]) -> list[dict]:
        """Plain-language, number-backed observations (no recommendations)."""
        if len(caps) < 2:
            return []
        by = {c["key"]: c for c in caps}
        out = []
        # 1) long-run returns of the category average (the same numbers as the growth chart)
        horizon = next((p for p in ("10Y", "7Y", "5Y", "3Y")
                        if all(c["average"]["cagr"].get(p) is not None for c in caps)), None)
        if horizon:
            n = int(horizon[:-1])
            ranked = sorted(caps, key=lambda c: -c["average"]["cagr"][horizon])
            parts = [f"{c['label'].lower()} {fmt_inr(10000 * (1 + c['average']['cagr'][horizon]) ** n)} "
                     f"({pct(c['average']['cagr'][horizon])} a year)" for c in ranked]
            top = ranked[0]["average"]["cagr"][horizon]
            out.append({"title": f"Returns over {n} years",
                        "text": f"\u20b910,000 invested {n} years ago in the average fund of each category became: "
                                + "; ".join(parts) + f". {pct(top)} a year for {n} years means the money grew "
                                f"{(1 + top) ** n:.1f}x - a total return of {pct((1 + top) ** n - 1, 0)}."})
        # 2) the price of those returns: deeper falls
        dds = [(c, c["average"]["drawdown"].get("max_drawdown")) for c in caps if c["average"].get("drawdown")]
        dds = [(c, d) for c, d in dds if d is not None]
        if len(dds) >= 2:
            dds.sort(key=lambda t: t[1])
            worst_c, worst = dds[0]
            dd = worst_c["average"]["drawdown"]
            rec = (f" and took {dd['recovery_days'] / 30.4:.0f} months to recover" if dd.get("recovery_days")
                   else " and had not fully recovered" if dd.get("recovered") is None else "")
            others = ", ".join(f"{c['label'].lower()} {pct(-d, 0)}" for c, d in dds[1:])
            out.append({"title": "The price: deeper falls",
                        "text": f"At its worst, the {worst_c['label'].lower()} category average fell {pct(-worst, 0)} "
                                f"(from {_month(dd['peak'])} to {_month(dd['trough'])}){rec}. "
                                f"Biggest falls for the others: {others}."})
        # 3) holding period: how often did investors lose money?
        hp = []
        for h in ("1", "3", "5", "7"):
            row = [(c, (c["average"].get("holding") or {}).get(h)) for c in caps]
            if all(r for _, r in row):
                hp.append((h, row))
        if hp:
            h1, row1 = hp[0]
            hl, rowl = hp[-1]
            first = ", ".join(f"{c['label'].lower()} {pct(r['pct_loss'], 0)}" for c, r in row1)
            last = ", ".join(f"{c['label'].lower()} {pct(r['worst'], 1)} a year" for c, r in rowl)
            out.append({"title": "Time in the market matters",
                        "text": f"Over {h1}-year holding periods the category average lost money this often: {first}. "
                                f"Over {hl}-year periods the worst outcome was: {last}."})
        # 4) leadership rotates
        complete = years[:-1]
        wins = {c["key"]: 0 for c in caps}
        spread_year, spread = None, 0.0
        for y in complete:
            vals = [(c["average"]["years"].get(str(y)), c) for c in caps]
            vals = [(v, c) for v, c in vals if v is not None]
            if len(vals) < len(caps):
                continue
            vals.sort(key=lambda t: -t[0])
            wins[vals[0][1]["key"]] += 1
            if vals[0][0] - vals[-1][0] > spread:
                spread, spread_year = vals[0][0] - vals[-1][0], (y, vals[0], vals[-1])
        counted = sum(wins.values())
        if counted:
            parts = ", ".join(f"{by[k]['label'].lower()} {v}" for k, v in sorted(wins.items(), key=lambda t: -t[1]))
            text = f"No category wins every year. Best category in each of the last {counted} calendar years: {parts}."
            if spread_year:
                y, (v1, c1), (v2, c2) = spread_year
                text += (f" The widest gap was in {y}: {c1['label'].lower()} {pct(v1, 1, True)} vs "
                         f"{c2['label'].lower()} {pct(v2, 1, True)}.")
            out.append({"title": "Leadership rotates", "text": text})
        # 5) SIP
        sips = [(c, c["average"].get("sip")) for c in caps if c["average"].get("sip")]
        if len(sips) == len(caps):
            yrs = int(round(sips[0][1]["years"]))
            parts = "; ".join(f"{c['label'].lower()} {fmt_inr(s['value'])} (XIRR {pct(s['xirr'])})" for c, s in
                              sorted(sips, key=lambda t: -t[1]["value"]))
            out.append({"title": f"A \u20b910,000 monthly SIP for {yrs} years",
                        "text": f"{fmt_inr(sips[0][1]['invested'])} invested in instalments grew to: {parts}."})
        return out

    # ------------------------------------------------------------ queries --
    def summary(self) -> dict | None:
        with self._lock:
            if self._summary is None and self.summary_path.exists():
                try:
                    self._summary = json.loads(self.summary_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    self._summary = None
            return self._summary

    def rows(self) -> list[dict]:
        """List rows (in-universe schemes with metrics), cached in memory."""
        with self._lock:
            if self._rows is not None:
                return self._rows
        with self.factory() as db:
            schemes = list(db.scalars(select(MFScheme).where(MFScheme.in_universe.is_(True))))
        out = []
        for s in schemes:
            m = s.metrics
            if not m:
                continue
            risk, dd, rel = m.get("risk") or {}, m.get("dd") or {}, m.get("rel") or {}
            out.append(_rnd({"code": s.code, "name": short_name(s.name), "full_name": s.name,
                        "house": short_house(s.fund_house), "group": s.group, "sub": s.sub_category,
                        "plan": s.plan, "nav": s.nav, "nav_date": s.nav_date.isoformat() if s.nav_date else None,
                        "since": m.get("since"), "age": m.get("age"), "ret": m.get("ret") or {},
                        "cagr": m.get("cagr") or {}, "years": m.get("years") or {},
                        "vol": risk.get("volatility"), "sharpe": risk.get("sharpe"), "sortino": risk.get("sortino"),
                        "max_dd": dd.get("max_drawdown"), "beta": rel.get("beta"), "alpha": rel.get("alpha"),
                        "rank": m.get("rank") or {}, "quartile": m.get("quartile") or {},
                        "bench": m.get("bench"), "stale": bool(m.get("stale"))}))
        with self._lock:
            self._rows = out
        return out

    def top(self, sort: str = "cagr_3y", group: str | None = None, sub: str | None = None,
            house: str | None = None, q: str | None = None, limit: int = 100) -> dict:
        if sort not in SORTS:
            raise ValueError(f"sort must be one of {', '.join(SORTS)}")
        path, desc = SORTS[sort]
        rows = [r for r in self.rows() if not r["stale"]]
        if group and group != "all":
            rows = [r for r in rows if r["group"] == group]
        if sub:
            subs = {s.strip() for s in sub.split(",") if s.strip()}
            rows = [r for r in rows if r["sub"] in subs]
        if house:
            rows = [r for r in rows if (r["house"] or "").lower() == house.lower()]
        if q:
            words = q.lower().split()
            rows = [r for r in rows if all(w in (r["full_name"] + " " + (r["house"] or "")).lower() for w in words)]
        key = (lambda r: _get(r, path)) if len(path) > 1 else (lambda r: r.get(path[0]))
        with_val = [r for r in rows if key(r) is not None]
        missing = len(rows) - len(with_val)
        with_val.sort(key=lambda r: key(r), reverse=desc)
        limit = max(1, min(int(limit), 1000))
        out = [{**r, "pos": i + 1} for i, r in enumerate(with_val[:limit])]
        summary = self.summary() or {}
        return {"rows": out, "matching": len(with_val), "without_metric": missing, "total": len(rows), "sort": sort,
                "as_of": summary.get("as_of"), "years": summary.get("years")}

    def categories(self) -> list[dict]:
        summary = self.summary() or {}
        cats = summary.get("categories", {})
        order = {g: i for i, g in enumerate(("Equity", "Index", "Hybrid", "Solution", "International", "Debt", "Other"))}
        out = [_rnd({"sub": k, "group": v["group"], "n": v["n"], "benchmark": v.get("benchmark"),
                     "median_cagr": v["median"]["cagr"], "median_ret": v["median"]["ret"],
                     "median_years": v["median"]["years"], "median_volatility": v["median"]["volatility"],
                     "median_sharpe": v["median"]["sharpe"], "median_max_drawdown": v["median"]["max_drawdown"]})
               for k, v in cats.items()]
        return sorted(out, key=lambda c: (order.get(c["group"], 9), -c["n"]))

    def houses(self) -> list[dict]:
        counts: dict[str, int] = {}
        for r in self.rows():
            if r["house"]:
                counts[r["house"]] = counts.get(r["house"], 0) + 1
        return [{"house": h, "n": n} for h, n in sorted(counts.items())]

    def compare(self) -> dict:
        summary = self.summary()
        if not summary or "compare" not in summary:
            raise LookupError("Fund data is not ready yet")
        return summary["compare"]

    def composite_for(self, sub: str) -> pd.Series:
        """Equal-weighted category average NAV (cached)."""
        with self._lock:
            if sub in self._composites:
                return self._composites[sub]
        codes = [r["code"] for r in self.rows() if r["sub"] == sub and not r["stale"]]
        if len(codes) < 3:
            return pd.Series(dtype=float)
        wide = self.load_wide(codes)
        comp = fm.composite(pd.concat({c: fm.clean_nav(wide[c].dropna()) for c in wide.columns}, axis=1, sort=True))
        with self._lock:
            self._composites[sub] = comp
        return comp

    def _scheme(self, code: int) -> MFScheme:
        with self.factory() as db:
            sc = db.get(MFScheme, int(code))
        if sc is None:
            raise LookupError(f"Scheme {code} not found")
        return sc

    def _series_for(self, code: int) -> pd.Series:
        s = fm.clean_nav(self.load_nav(code))
        if s.empty and not isinstance(self.provider, SyntheticFundProvider):
            # not in the tracked universe (e.g. a regular plan): fetch its history on demand
            try:
                s = self.provider.fetch_history(code)
                self.store_history(code, s)
                s = fm.clean_nav(s)
            except Exception as exc:
                log.warning("history for %s unavailable: %s", code, exc)
        elif s.empty:
            try:
                s = fm.clean_nav(self.provider.fetch_history(code))
            except KeyError:
                pass
        return s

    def fund(self, code: int) -> dict:
        """Everything the fund page shows."""
        sc = self._scheme(code)
        s = self._series_for(code)
        if s.empty:
            raise LookupError(f"No NAV history for scheme {code}")
        summary = self.summary() or {}
        rf = float(self.prefs.get("india_risk_free_rate"))
        years = summary.get("years") or fm.last_n_years(s.index[-1], 10)
        cat = (summary.get("categories") or {}).get(sc.sub_category or "", {})
        m = sc.metrics or {}
        info = {"group": sc.group, "sub_category": sc.sub_category, "name": sc.name}
        bkey = m.get("bench")
        if bkey is None and sc.group:
            bkey = self._benchmark_for(info, summary.get("benchmarks") or {})
        bmeta = (summary.get("benchmarks") or {}).get(bkey) if bkey else None
        bench = fm.clean_nav(self.load_nav(bmeta["code"])) if bmeta and bmeta["code"] != sc.code else pd.Series(dtype=float)
        if bmeta and bmeta["code"] == sc.code:
            bench = s
        comp = self.composite_for(sc.sub_category) if sc.sub_category else pd.Series(dtype=float)

        def aligned(other: pd.Series) -> list:
            if other is None or other.empty:
                return []
            o = other.reindex(other.index.union(s.index)).ffill(limit=7).reindex(s.index)
            o = o.where(s.index >= other.index[0])
            return [None if not np.isfinite(v) else round(float(v), 4) for v in o.values]

        tr = fm.trailing_returns(s)
        btr = fm.trailing_returns(bench) if not bench.empty else {}
        ctr = fm.trailing_returns(comp) if not comp.empty else {}
        trailing = []
        for p in ("1M", "3M", "6M", "YTD", "1Y", "3Y", "5Y", "7Y", "10Y", "MAX"):
            v = tr.get(p)
            if v is None:
                continue
            row = {"period": p, "total": v["total"], "cagr": v.get("cagr"),
                   "growth_10k": fm.growth_of(10000, v["total"]),
                   "bench_total": (btr.get(p) or {}).get("total") if p != "MAX" else None,
                   "bench_cagr": (btr.get(p) or {}).get("cagr") if p != "MAX" else None,
                   "cat_median_total": (cat.get("median", {}).get("ret") or {}).get(p),
                   "cat_median_cagr": (cat.get("median", {}).get("cagr") or {}).get(p),
                   "cat_avg_total": (ctr.get(p) or {}).get("total") if p != "MAX" else None,
                   "rank": (m.get("rank") or {}).get(p), "quartile": (m.get("quartile") or {}).get(p)}
            if p == "MAX":
                row.update({"since": v.get("since"), "years": v.get("years")})
            trailing.append(row)

        # year by year, with the fund's rank among its category that year
        fy = fm.calendar_returns(s, years)
        by_ = fm.calendar_returns(bench, years) if not bench.empty else {}
        peers = [r for r in self.rows() if r["sub"] == sc.sub_category and not r["stale"]]
        own = next((r for r in peers if r["code"] == sc.code), None)
        calendar = []
        for y in years:
            v = fy.get(y)
            peer_vals = [r["years"].get(str(y)) for r in peers if r["years"].get(str(y)) is not None]
            mine = own["years"].get(str(y)) if own else (round(v, 5) if v is not None else None)
            rank = None
            if mine is not None and peer_vals:
                rank = min(sum(1 for x in peer_vals if x > mine + 1e-9) + 1, len(peer_vals))
            calendar.append({"year": y, "ytd": y == years[-1], "fund": v, "benchmark": by_.get(y),
                             "category_median": (cat.get("median", {}).get("years") or {}).get(str(y)),
                             "rank": rank, "n": len(peer_vals) if v is not None else None})

        roll_f = fm.rolling_cagr(s, 3)
        roll_b = fm.rolling_cagr(bench, 3) if not bench.empty else pd.Series(dtype=float)
        roll_c = fm.rolling_cagr(comp, 3) if not comp.empty else pd.Series(dtype=float)
        rolling = {"years": 3, "dates": [fm._d(d) for d in roll_f.index],
                   "fund": [round(float(v), 5) for v in roll_f.values],
                   "benchmark": [None if pd.isna(v) else round(float(v), 5) for v in roll_b.reindex(roll_f.index).values],
                   "category": [None if pd.isna(v) else round(float(v), 5) for v in roll_c.reindex(roll_f.index).values],
                   "summary": fm.rolling_summary(roll_f, roll_b if len(roll_b) else None)}

        peer_rows = sorted((r for r in peers if r["cagr"].get("3Y") is not None), key=lambda r: -r["cagr"]["3Y"])
        position = next((i + 1 for i, r in enumerate(peer_rows) if r["code"] == sc.code), None)
        sip_years = 10 if tr.get("10Y") else 5 if tr.get("5Y") else 3 if tr.get("3Y") else 1 if tr.get("1Y") else None
        out = {
            "scheme": {"code": sc.code, "name": sc.name, "short_name": short_name(sc.name),
                       "fund_house": sc.fund_house, "house": short_house(sc.fund_house),
                       "amfi_category": sc.amfi_category, "group": sc.group, "sub_category": sc.sub_category,
                       "plan": sc.plan, "option": sc.option, "isin": sc.isin_growth, "nav": sc.nav,
                       "nav_date": sc.nav_date.isoformat() if sc.nav_date else None, "in_universe": sc.in_universe},
            "metrics": m or self._clean_json({"risk": fm.risk_stats(s, rf), "dd": fm.drawdown_stats(s, 10)}),
            "benchmark": ({"key": bkey, "name": bkey, "via": bmeta["name"], "via_code": bmeta["code"],
                           "since": bmeta.get("since")} if bmeta else None),
            "category": {"name": sc.sub_category, "group": sc.group, "n": cat.get("n"),
                         "since": fm._d(comp.index[0]) if not comp.empty else None},
            "series": {"dates": [fm._d(d) for d in s.index], "nav": [round(float(v), 4) for v in s.values],
                       "benchmark": aligned(bench), "category": aligned(comp)},
            "trailing": trailing,
            "calendar": calendar,
            "rolling": rolling,
            "holding": fm.holding_periods(s),
            "drawdown": fm.drawdown_stats(s, None),
            "peers": {"position": position, "n": len(peer_rows),
                      "top": [{k: r[k] for k in ("code", "name", "house", "cagr", "max_dd", "vol")} for r in peer_rows[:5]]},
            "sip": self._sip_block(s, bench, comp, 10000, sip_years) if sip_years else None,
            "as_of": fm._d(s.index[-1]), "rf": rf, "disclaimer": DISCLAIMER,
        }
        return self._clean_json(out)

    def _sip_block(self, s, bench, comp, amount: float, years: float) -> dict | None:
        res = fm.sip(s, amount, years)
        if not res:
            return None
        res["benchmark"] = {k: v for k, v in (fm.sip(bench, amount, years, end=s.index[-1]) or {}).items() if k != "path"} \
            if bench is not None and not bench.empty else None
        res["category"] = {k: v for k, v in (fm.sip(comp, amount, years, end=s.index[-1]) or {}).items() if k != "path"} \
            if comp is not None and not comp.empty else None
        return res

    def sip(self, code: int, amount: float, years: float) -> dict:
        if not (100 <= amount <= 10_000_000):
            raise ValueError("amount must be between 100 and 1,00,00,000")
        if not (0.5 <= years <= 20):
            raise ValueError("years must be between 0.5 and 20")
        sc = self._scheme(code)
        s = self._series_for(code)
        summary = self.summary() or {}
        info = {"group": sc.group, "sub_category": sc.sub_category, "name": sc.name}
        bkey = (sc.metrics or {}).get("bench") or self._benchmark_for(info, summary.get("benchmarks") or {})
        bmeta = (summary.get("benchmarks") or {}).get(bkey) if bkey else None
        bench = fm.clean_nav(self.load_nav(bmeta["code"])) if bmeta else None
        comp = self.composite_for(sc.sub_category) if sc.sub_category else None
        res = self._sip_block(s, bench, comp, amount, years)
        if res is None:
            raise ValueError(f"This fund has less than {years:g} years of history")
        return self._clean_json(res)


# Educational notes shown under the Large vs Mid vs Small comparison. General
# characteristics of the categories (SEBI definitions), not recommendations.
CAP_GUIDE = [
    {"key": "Large Cap", "title": "Large-cap funds",
     "what": "Invest at least 80% in India's 100 largest listed companies (SEBI definition).",
     "behaviour": "The steadiest of the three: smaller falls in crashes, usually lower long-run returns than mid or "
                  "small caps. Many active large-cap funds struggle to beat a low-cost NIFTY 50 index fund.",
     "horizon": "Commonly used as the core equity holding, for goals roughly 5+ years away."},
    {"key": "Mid Cap", "title": "Mid-cap funds",
     "what": "Invest at least 65% in companies ranked 101-250 by market value.",
     "behaviour": "Faster-growing businesses with bumpier prices: higher long-run returns in many periods, but "
                  "falls of 30-40% or more have happened.",
     "horizon": "Usually suggested only for goals 7+ years away, so there is time to recover from a fall."},
    {"key": "Small Cap", "title": "Small-cap funds",
     "what": "Invest at least 65% in companies ranked 251st and below.",
     "behaviour": "The highest potential and the highest risk: the biggest gains in booms, the deepest falls "
                  "(50%+ at times) and multi-year dry spells. Fund-to-fund differences are also the widest.",
     "horizon": "Usually only for long goals (8-10+ years), as a smaller part of a diversified portfolio."},
    {"key": "Mix", "title": "Mixing them",
     "what": "Flexi-cap, multi-cap and large & mid-cap funds hold a blend; a common approach is a large-cap or "
             "index core with smaller mid/small-cap portions.",
     "behaviour": "How much to put where depends on your goal, time horizon and how big a temporary fall you can "
                  "live with without selling.",
     "horizon": "Reviewing the mix once a year (rebalancing) keeps the risk where you intended."},
]
