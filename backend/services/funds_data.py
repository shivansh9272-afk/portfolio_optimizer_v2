"""
funds_data.py
-------------
Where Indian mutual-fund data comes from.

* ``AmfiProvider`` (live mode)
    - **Scheme list and today's NAVs** from AMFI, the Association of Mutual
      Funds in India: https://www.amfiindia.com/spages/NAVAll.txt - one
      semicolon-separated file with every open-ended scheme, grouped under
      category headers ("Open Ended Schemes(Equity Scheme - Large Cap Fund)")
      and fund-house headers. AMFI publishes it every business day evening.
    - **NAV history** of a scheme from https://api.mfapi.in/mf/<code>, a free
      public mirror of AMFI's historical NAVs (JSON, newest first).
* ``SyntheticFundProvider`` (offline mode / tests) - a few hundred simulated
  schemes whose NAVs are driven by the same simulated Indian market as the
  NIFTY 50 page, so the offline app behaves like the real one.

Both return the same shapes: ``SchemeRow`` objects and a pandas Series of
NAVs indexed by date.
"""

from __future__ import annotations

import json
import logging
import math
import re
import time
import zlib
from dataclasses import dataclass
from datetime import date, datetime

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

AMFI_NAV_URLS = ("https://www.amfiindia.com/spages/NAVAll.txt", "https://portal.amfiindia.com/spages/NAVAll.txt")
MFAPI_URL = "https://api.mfapi.in/mf/{code}"
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) WealthlyPortfolioApp/2.0 (+mutual fund NAVs)"
HISTORY_START = date(2013, 1, 1)      # direct plans exist since 1 Jan 2013 (SEBI); enough for 10-year views


@dataclass
class SchemeRow:
    code: int
    name: str
    fund_house: str | None
    amfi_category: str | None
    isin_growth: str | None
    isin_reinvest: str | None
    nav: float | None
    nav_date: date | None


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------
# AMFI sub-category (the part after "Equity Scheme - ") -> our short label
_SUB_LABELS = {
    "large cap fund": "Large Cap", "mid cap fund": "Mid Cap", "small cap fund": "Small Cap",
    "flexi cap fund": "Flexi Cap", "multi cap fund": "Multi Cap", "large & mid cap fund": "Large & Mid Cap",
    "elss": "ELSS (tax saving)", "focused fund": "Focused", "value fund": "Value", "contra fund": "Contra",
    "dividend yield fund": "Dividend Yield", "sectoral/ thematic": "Sectoral / Thematic",
    "sectoral/thematic": "Sectoral / Thematic",
    "aggressive hybrid fund": "Aggressive Hybrid", "balanced hybrid fund": "Balanced Hybrid",
    "conservative hybrid fund": "Conservative Hybrid", "arbitrage fund": "Arbitrage",
    "equity savings": "Equity Savings", "multi asset allocation": "Multi Asset",
    "dynamic asset allocation or balanced advantage": "Balanced Advantage",
    "index funds": "Index Funds", "fof overseas": "International FoF", "fof domestic": "Domestic FoF",
    "retirement fund": "Retirement", "children's fund": "Children's", "childrens fund": "Children's",
    # names AMFI uses since 2026 ("Equity Schemes - ...", "Hybrid Schemes - ...", ...)
    "elss- tax saver fund": "ELSS (tax saving)", "elss - tax saver fund": "ELSS (tax saving)",
    "elss tax saver fund": "ELSS (tax saving)", "sectoral fund": "Sectoral / Thematic",
    "thematic fund": "Sectoral / Thematic", "equity savings fund": "Equity Savings",
    "multi asset allocation fund": "Multi Asset",
    "balanced advantage fund/ dynamic asset allocation": "Balanced Advantage",
    "balanced advantage fund/dynamic asset allocation": "Balanced Advantage",
    "equity funds": "Index Funds", "fund of funds investing overseas": "International FoF",
    "fund of funds scheme (domestic)": "Domestic FoF", "childrens' fund": "Children's",
}
GROUPS = ("Equity", "Hybrid", "Index", "International", "Solution", "Debt", "Other")


def classify(category: str | None, name: str) -> dict:
    """AMFI category + scheme name -> group, sub-category, plan and option."""
    cat = re.sub(r"\s+", " ", (category or "").replace("\u2019", "'").replace("**", "")).strip()
    # "Equity Scheme - Large Cap Fund" / "Equity Schemes - Large Cap Fund" / "Index Funds - Equity Funds"
    head, _, tail = cat.partition(" - ")
    head_l, tail_l = head.strip().lower(), tail.strip().lower()
    sub = _SUB_LABELS.get(tail_l) or (tail.strip().replace(" Fund", "") if tail else None)
    if head_l.startswith("equity"):
        group = "Equity"
    elif head_l.startswith("hybrid"):
        group = "Hybrid"
    elif head_l.startswith(("debt", "income/debt", "income", "gilt", "money market")):
        group = "Debt"
    elif head_l.startswith(("solution", "children", "life cycle")):
        group, sub = "Solution", sub or head.strip()
    elif head_l.startswith("index fund"):                 # "Index Funds - Equity / Debt / Hybrid Fund(s)"
        group = {"debt funds": "Debt", "hybrid fund": "Hybrid"}.get(tail_l, "Index")
        sub = {"Debt": "Debt Index Funds", "Hybrid": "Hybrid Index Funds"}.get(group, "Index Funds")
    elif head_l.startswith("exchange traded"):
        group = "ETF"
    elif head_l.startswith("overseas fund of funds"):
        group, sub = "International", "International FoF"
    elif head_l.startswith("fund of funds"):
        group, sub = "Other", "Domestic FoF"
    elif head_l.startswith("other"):
        group = {"index funds": "Index", "fof overseas": "International"}.get(tail_l, "Other")
        if "etf" in tail_l:
            group = "ETF"
    else:
        group = "Other"
    # AMFI files bond-index funds (target-maturity SDL / gilt / PSU-bond funds)
    # under "Index Funds" too - they belong with debt, not with equity indices
    if group == "Index" and re.search(r"\b(sdl|gilt|g-?sec|bonds?|crisil|ibx|t-?bill|treasury|target maturity|"
                                      r"corporate|aaa|money market|liquid)\b", name, re.I):
        group, sub = "Debt", "Debt Index Funds"
    # "Dividend Yield" is a fund *category*, not the dividend (IDCW) option
    n = re.sub(r"dividend\s+yield", "", name.lower())
    plan = "direct" if re.search(r"\bdirect\b|\bdir\b", n) else "regular"
    if re.search(r"idcw|dividend|payout|reinvest|income distribution|\bbonus\b", n):
        option = "idcw"
    elif re.search(r"growth|cumulative|accumulat|\bgr\b", n):
        option = "growth"
    else:
        option = "other"          # e.g. segregated portfolios, unclaimed-amount plans
    if re.search(r"segregated|unclaimed", n):
        option = "other"
    return {"group": group, "sub_category": sub, "plan": plan, "option": option}


def universe_groups(setting: str) -> set[str]:
    """Scheme groups tracked for a `mf_universe` preference value."""
    base = {"Equity", "Index", "International"}
    if setting == "equity":
        return base
    if setting == "all":
        return base | {"Hybrid", "Solution", "Debt"}
    return base | {"Hybrid", "Solution"}


# ---------------------------------------------------------------------------
# Parsers (pure functions - unit tested with recorded-style samples)
# ---------------------------------------------------------------------------
def _to_float(x) -> float | None:
    try:
        v = float(str(x).strip().replace(",", ""))
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) and v > 0 else None


def _to_date(x) -> date | None:
    s = str(x).strip()
    for fmt in ("%d-%b-%Y", "%d-%m-%Y", "%Y-%m-%d", "%d-%B-%Y"):
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    return None


def parse_navall(text: str) -> list[SchemeRow]:
    """Parse AMFI's NAVAll.txt.

        Scheme Code;ISIN Div Payout/ ISIN Growth;ISIN Div Reinvestment;Scheme Name;Net Asset Value;Date
        <blank>
        Open Ended Schemes(Equity Scheme - Large Cap Fund)
        <blank>
        Aditya Birla Sun Life Mutual Fund
        <blank>
        119551;INF209K01YY7;-;Aditya Birla ... - Direct Plan - Growth;512.3456;09-Oct-2026

    The header line gives the column positions; category and fund-house lines
    are the non-blank lines without semicolons. Close-ended and interval
    schemes are skipped (they can't be bought or sold on demand).
    """
    rows: list[SchemeRow] = []
    cols = None
    category = fund_house = None
    open_ended = True
    for raw in text.splitlines():
        line = raw.strip().lstrip("﻿")
        if not line:
            continue
        if ";" not in line:
            m = re.match(r"^(open ended|close ended|interval fund)\s*schemes?\s*\(\s*(.+?)\s*\)\s*$", line, re.I)
            if m:
                open_ended = m.group(1).lower() == "open ended"
                category = re.sub(r"\s+", " ", m.group(2)).strip()
            else:
                fund_house = line
            continue
        parts = [p.strip() for p in line.split(";")]
        if cols is None or parts[0].lower().startswith("scheme code"):
            lower = [p.lower() for p in parts]
            cols = {
                "code": 0,
                "name": next((i for i, p in enumerate(lower) if "scheme name" in p), 3),
                "isin1": next((i for i, p in enumerate(lower) if "isin" in p and ("growth" in p or "payout" in p)), 1),
                "isin2": next((i for i, p in enumerate(lower) if "reinvest" in p), 2),
                "nav": next((i for i, p in enumerate(lower) if "net asset value" in p), 4),
                # newer files split the plan and option out of the scheme name
                "plan": next((i for i, p in enumerate(lower) if p == "plan"), None),
                "option": next((i for i, p in enumerate(lower) if p == "option"), None),
                "date": max(i for i, p in enumerate(lower) if p == "date") if "date" in lower else len(parts) - 1,
            }
            if parts[0].lower().startswith("scheme code"):
                continue
        if not open_ended or not parts[0].isdigit() or len(parts) <= max(v for v in cols.values() if v is not None):
            continue
        isin = lambda v: v if re.fullmatch(r"IN[A-Z0-9]{10}", v or "") else None  # noqa: E731
        name = re.sub(r"\s+", " ", parts[cols["name"]]).strip()
        # "Axis Children's Fund" + "Direct Plan" + "Growth Option" -> "Axis Children's Fund - Direct Plan - Growth Option"
        # (the old single-column form, which the classifier and short names read)
        extra = [parts[cols[k]].strip() for k in ("plan", "option") if cols[k] is not None and parts[cols[k]].strip()]
        if extra:
            name = " - ".join([name, *extra])
        rows.append(SchemeRow(
            code=int(parts[0]), name=name, fund_house=fund_house,
            amfi_category=category, isin_growth=isin(parts[cols["isin1"]]), isin_reinvest=isin(parts[cols["isin2"]]),
            nav=_to_float(parts[cols["nav"]]), nav_date=_to_date(parts[cols["date"]])))
    return rows


def parse_mfapi(payload: dict | str) -> tuple[dict, pd.Series]:
    """mfapi.in JSON -> (meta, NAV series ascending by date).

        {"meta": {"fund_house": ..., "scheme_category": ..., "scheme_code": 119551, ...},
         "data": [{"date": "09-10-2026", "nav": "512.34560"}, ...],   # newest first
         "status": "SUCCESS"}
    """
    d = json.loads(payload) if isinstance(payload, str) else payload
    if not isinstance(d, dict) or not isinstance(d.get("data"), list):
        raise ValueError("unexpected mfapi.in response")
    dates, navs = [], []
    for item in d["data"]:
        dt = _to_date(item.get("date"))
        nav = _to_float(item.get("nav"))
        if dt and nav:
            dates.append(dt)
            navs.append(nav)
    s = pd.Series(navs, index=pd.DatetimeIndex(dates), dtype=float).sort_index()
    s = s[~s.index.duplicated(keep="last")]
    return d.get("meta") or {}, s


# ---------------------------------------------------------------------------
# Providers
# ---------------------------------------------------------------------------
class FundDataProvider:
    name = "base"

    def fetch_scheme_list(self) -> list[SchemeRow]:
        raise NotImplementedError

    def fetch_history(self, code: int) -> pd.Series:
        raise NotImplementedError


class AmfiProvider(FundDataProvider):
    """Real data: AMFI's daily NAV file + mfapi.in history (see module docstring)."""

    name = "amfi"

    def __init__(self, timeout: float = 30.0):
        import requests

        self.session = requests.Session()
        self.session.headers.update({"User-Agent": USER_AGENT, "Accept-Encoding": "gzip, deflate"})
        self.timeout = timeout

    def _get(self, url: str, tries: int = 3):
        last = None
        for attempt in range(tries):
            try:
                r = self.session.get(url, timeout=self.timeout)
                if r.status_code == 200 and r.content:
                    return r
                last = RuntimeError(f"HTTP {r.status_code} from {url}")
                if r.status_code in (404, 410):
                    break
            except Exception as exc:              # network error / timeout
                last = exc
            time.sleep(2 * (attempt + 1))
        raise last or RuntimeError(f"no data from {url}")

    def fetch_scheme_list(self) -> list[SchemeRow]:
        errors = []
        for url in AMFI_NAV_URLS:
            try:
                r = self._get(url)
                rows = parse_navall(r.content.decode("utf-8", errors="replace"))
                if len(rows) > 1000:
                    return rows
                errors.append(f"{url}: only {len(rows)} schemes")
            except Exception as exc:
                errors.append(f"{url}: {exc}")
        log.warning("AMFI NAV file unavailable: %s", "; ".join(errors))
        offline = all(("connect" in e.lower() or "proxy" in e.lower() or "resolve" in e.lower()
                       or "timed out" in e.lower()) for e in errors)
        raise RuntimeError("Couldn't reach amfiindia.com - check the internet connection (or a firewall / VPN "
                           "blocking it) and try again." if offline else
                           "The AMFI NAV file couldn't be read right now - AMFI's site may be busy; try again later.")

    def fetch_history(self, code: int) -> pd.Series:
        r = self._get(MFAPI_URL.format(code=int(code)))
        _meta, s = parse_mfapi(r.json())
        return s


class SyntheticFundProvider(FundDataProvider):
    """Simulated Indian mutual funds for offline mode and tests.

    Each scheme's daily return = its category's exposure to the simulated
    NIFTY 50 plus the mid-cap and small-cap "size premia" (how much the
    Midcap 150 / Smallcap 250 indices beat or trailed the NIFTY 50), sector,
    US-market or bond factors, a persistent skill term and noise, minus the
    expense ratio. The size premia follow the real calendar-year pattern
    (approximate) - small caps' big years (2014, 2017, 2021, 2023) and their
    crashes (2008, 2011, 2018-19) - so the Large vs Mid vs Small comparison
    behaves like the real one; later years are random. Index funds track
    their simulated index; regular plans cost ~0.8%/yr more than direct
    plans. Fund houses are fictional and tagged "(sim)".
    """

    name = "synthetic"
    HOUSES = ["Aurora", "Banyan", "Cedar", "Deodar", "Ember", "Fable", "Garnet", "Harbor", "Indigo Hill",
              "Juniper", "Kestrel", "Lumen", "Meridian", "Nimbus", "Orchid", "Pinnacle"]
    # sub-category, group, AMFI category, number of funds, NIFTY beta, mid premium, small premium,
    # extra idiosyncratic vol, special factor
    PLAN = [
        ("Large Cap", "Equity", "Equity Scheme - Large Cap Fund", 14, 0.95, 0.08, 0.0, 0.025, None),
        ("Mid Cap", "Equity", "Equity Scheme - Mid Cap Fund", 13, 1.0, 0.75, 0.1, 0.035, None),
        ("Small Cap", "Equity", "Equity Scheme - Small Cap Fund", 12, 1.0, 0.15, 0.75, 0.045, None),
        ("Flexi Cap", "Equity", "Equity Scheme - Flexi Cap Fund", 14, 0.97, 0.25, 0.1, 0.03, None),
        ("Large & Mid Cap", "Equity", "Equity Scheme - Large & Mid Cap Fund", 10, 1.0, 0.45, 0.05, 0.03, None),
        ("Multi Cap", "Equity", "Equity Scheme - Multi Cap Fund", 8, 1.0, 0.3, 0.3, 0.035, None),
        ("ELSS (tax saving)", "Equity", "Equity Scheme - ELSS", 12, 0.97, 0.2, 0.1, 0.03, None),
        ("Focused", "Equity", "Equity Scheme - Focused Fund", 8, 0.95, 0.15, 0.05, 0.045, None),
        ("Value", "Equity", "Equity Scheme - Value Fund", 6, 1.0, 0.2, 0.15, 0.035, None),
        ("Sectoral / Thematic", "Equity", "Equity Scheme - Sectoral/ Thematic", 14, 0.85, 0.2, 0.1, 0.05, "sector"),
        ("Aggressive Hybrid", "Hybrid", "Hybrid Scheme - Aggressive Hybrid Fund", 8, 0.7, 0.1, 0.03, 0.02, "bond"),
        ("Balanced Advantage", "Hybrid", "Hybrid Scheme - Dynamic Asset Allocation or Balanced Advantage", 8, 0.5, 0.05, 0.0, 0.015, "bond"),
        ("Arbitrage", "Hybrid", "Hybrid Scheme - Arbitrage Fund", 4, 0.0, 0.0, 0.0, 0.002, "cash"),
        ("Index Funds", "Index", "Other Scheme - Index Funds", 0, 1.0, 0.0, 0.0, 0.0, None),
        ("International FoF", "International", "Other Scheme - FoF Overseas", 4, 0.0, 0.0, 0.0, 0.02, "us"),
        ("Retirement", "Solution", "Solution Oriented Scheme - Retirement Fund", 3, 0.6, 0.1, 0.0, 0.02, "bond"),
        ("Overnight", "Debt", "Debt Scheme - Overnight Fund", 2, 0.0, 0.0, 0.0, 0.0005, "cash"),
        ("Liquid", "Debt", "Debt Scheme - Liquid Fund", 3, 0.0, 0.0, 0.0, 0.0008, "cash"),
    ]
    INDEX_FUNDS = [("Nifty 50 Index Fund", 1.0, 0.0, 0.0), ("Nifty Next 50 Index Fund", 1.0, 0.55, 0.05),
                   ("Nifty Midcap 150 Index Fund", 1.0, 1.0, 0.0), ("Nifty Smallcap 250 Index Fund", 1.0, 0.0, 1.0),
                   ("Nifty 500 Index Fund", 1.0, 0.17, 0.08), ("BSE Sensex Index Fund", 0.98, 0.0, 0.0)]
    # average yearly skill (alpha before costs) of active funds: Indian small/mid-cap
    # managers have on average beaten their indices, large-cap managers have not
    SKILL = {"Large Cap": 0.0, "Mid Cap": 0.01, "Small Cap": 0.025}
    # calendar-year price returns (approximate) of NIFTY Midcap 150 / Smallcap 250
    # (Midcap 100 / Smallcap 100 before those indices existed)
    MID_YEARS = {2008: -0.59, 2009: 0.99, 2010: 0.19, 2011: -0.31, 2012: 0.39, 2013: -0.05, 2014: 0.55,
                 2015: 0.07, 2016: 0.06, 2017: 0.55, 2018: -0.13, 2019: -0.01, 2020: 0.25, 2021: 0.46,
                 2022: 0.03, 2023: 0.44, 2024: 0.24, 2025: 0.05}
    SMALL_YEARS = {2008: -0.69, 2009: 1.05, 2010: 0.04, 2011: -0.42, 2012: 0.37, 2013: -0.09, 2014: 0.62,
                   2015: 0.06, 2016: 0.02, 2017: 0.57, 2018: -0.27, 2019: -0.08, 2020: 0.26, 2021: 0.62,
                   2022: -0.03, 2023: 0.49, 2024: 0.27, 2025: -0.06}

    def __init__(self, market, seed: int = 11):
        """market: the SyntheticProvider (its simulated NIFTY and US factors)."""
        self.market = market
        self.seed = seed
        self.days = market.days
        self._schemes: list[dict] | None = None
        self._cache: dict[int, pd.Series] = {}
        self._factors()

    def _rng(self, key: str) -> np.random.Generator:
        return np.random.default_rng([self.seed, zlib.crc32(key.encode())])

    def _factors(self) -> None:
        n = len(self.days)
        rng = self._rng("factors")
        m = self.market
        logdiff = lambda lvl: np.r_[0.0, np.diff(np.log(lvl))]  # noqa: E731
        # the simulated NIFTY 50 the NIFTY page shows (price index; dividends added per fund)
        self.mkt = logdiff(m._index_series("^NSEI")[0])
        # size premia = how much the Midcap 150 / Smallcap 250 beat the NIFTY 50 each
        # year (log). Daily noise (plus some extra market sensitivity: smaller
        # stocks have betas above 1) is re-centred so every past calendar year
        # matches the yearly pattern; later years drift at the long-run average.
        years = self.days.year.values
        nifty_year = {y: float(self.mkt[years == y].sum()) for y in np.unique(years)}

        def premium(table: dict, default: float, sigma: float, beta: float, key: str) -> np.ndarray:
            x = self._rng(key).normal(0.0, sigma / math.sqrt(252), n) + beta * self.mkt
            for y in np.unique(years):
                idx = years == y
                target = (math.log(1 + table[y]) - nifty_year[y]) if y in table else default * idx.sum() / 252
                x[idx] += (target - x[idx].sum()) / idx.sum()
            return x

        self.mid = premium(self.MID_YEARS, 0.03, 0.07, 0.12, "mid")
        self.small = premium(self.SMALL_YEARS, 0.02, 0.11, 0.22, "small")
        self.bond = rng.normal(0.072 / 252, 0.025 / math.sqrt(252), n)            # ~7%/yr, low vol
        self.cash = np.full(n, 0.064 / 252) + rng.normal(0, 0.0004 / math.sqrt(252), n)
        # US stocks (S&P 500 with dividends) seen from India: add the rupee's move against the dollar
        self.usd = logdiff(m._index_series("^GSPC")[0]) + 0.013 / 252 + logdiff(m._index_series("INR=X")[0])
        self.sectors = [m.sector_in[s] for s in sorted(m.sector_in)] or [np.zeros(n)]
        self.anchor = m._anchor_idx()

    def _scheme_specs(self) -> list[dict]:
        if self._schemes is not None:
            return self._schemes
        rng = self._rng("schemes")
        specs: list[dict] = []
        code = 990001
        sectoral = ["Banking & Financial Services", "Technology", "Pharma & Healthcare", "Infrastructure",
                    "Consumption", "Manufacturing", "PSU"]
        for sub, group, cat, count, beta, mid, small, idio, kind in self.PLAN:
            names = ([(f, b, md, sm) for f, b, md, sm in self.INDEX_FUNDS for _ in range(2)]
                     if sub == "Index Funds" else [(None, beta, mid, small)] * count)
            offset = int(rng.integers(len(self.HOUSES)))
            for i, (fname, b, md, sm) in enumerate(names):
                house = self.HOUSES[(offset + i) % len(self.HOUSES)]     # one fund per house per category
                label = fname or f"{sub.replace(' (tax saving)', ' Tax Saver').replace(' / ', ' & ')} Fund"
                if sub == "Sectoral / Thematic":
                    label = sectoral[i % len(sectoral)] + " Fund"
                base_name = f"{house} {label}"
                # most funds predate direct plans (2013); some launched later, down to ~1.5 years ago
                launch_idx = 0 if rng.random() < 0.72 else int(rng.integers(0, max(1, self.anchor - 380)))
                equity_like = kind not in ("cash", "us")
                spec = {"sub": sub, "group": group, "cat": cat, "beta": b * rng.uniform(0.92, 1.06),
                        "mid": md * rng.uniform(0.8, 1.2), "small": sm * rng.uniform(0.8, 1.2),
                        "idio": idio * rng.uniform(0.7, 1.3), "kind": kind, "index": fname is not None,
                        "skill": (rng.normal(self.SKILL.get(sub, 0.005), 0.015) if fname is None and equity_like
                                  else rng.normal(0.0, 0.001)),
                        "ter": (0.002 if fname else 0.003 if kind == "cash" else rng.uniform(0.005, 0.011)),
                        "div": 0.012 if equity_like else 0.0,      # dividends of the stocks held (reinvested)
                        "sector": int(rng.integers(len(self.sectors))), "launch": launch_idx,
                        "house": f"{house} Mutual Fund (sim)", "base": base_name}
                for plan in ("Direct", "Regular"):
                    specs.append({**spec, "code": code, "plan": plan.lower(),
                                  "name": f"{base_name} - {plan} Plan - Growth"})
                    code += 1
        self._schemes = specs
        return specs

    def _nav_path(self, spec: dict) -> pd.Series:
        rng = self._rng(f"nav:{spec['base']}")                 # same path for both plans
        n = len(self.days)
        k = spec["kind"]
        if k == "cash":
            r = self.cash + rng.normal(0, 0.0002, n)
        elif k == "us":
            r = 0.95 * self.usd + rng.normal(0, spec["idio"] / math.sqrt(252), n)
        else:
            r = spec["beta"] * self.mkt + spec["mid"] * self.mid + spec["small"] * self.small
            if k == "bond":
                r = r + (1 - spec["beta"]) * self.bond
            if k == "sector":
                r = r + 0.8 * self.sectors[spec["sector"]]
            # the ~1.2% dividend yield of the stocks held is reinvested in a growth plan's NAV
            r = r + spec["div"] * min(spec["beta"], 1.0) / 252
            r = r + rng.normal(0, spec["idio"] / math.sqrt(252), n)
        ter = spec["ter"] + (0.008 if spec["plan"] == "regular" and k != "cash" else
                             0.003 if spec["plan"] == "regular" else 0.0)
        r = r + spec["skill"] / 252 - ter / 252
        nav = 10.0 * np.exp(np.cumsum(r[spec["launch"]:]))
        return pd.Series(nav, index=self.days[spec["launch"]:])

    def fetch_scheme_list(self) -> list[SchemeRow]:
        out = []
        for sp in self._scheme_specs():
            s = self.fetch_history(sp["code"])
            if s.empty:
                continue
            out.append(SchemeRow(code=sp["code"], name=sp["name"], fund_house=sp["house"], amfi_category=sp["cat"],
                                 isin_growth=None, isin_reinvest=None, nav=round(float(s.iloc[-1]), 4),
                                 nav_date=s.index[-1].date()))
        return out

    def fetch_history(self, code: int) -> pd.Series:
        code = int(code)
        anchor = self.market._anchor_idx()             # last completed session moves with the clock
        key = (code, anchor)
        if key not in self._cache:
            spec = next((s for s in self._scheme_specs() if s["code"] == code), None)
            if spec is None:
                raise KeyError(code)
            s = self._nav_path(spec).round(4)
            last = self.days[anchor]
            self._cache[key] = s[(s.index >= pd.Timestamp(HISTORY_START)) & (s.index <= last)]
        return self._cache[key]
