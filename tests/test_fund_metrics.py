"""Mutual-fund maths (services/fund_metrics.py) and the AMFI / mfapi.in parsers
(services/funds_data.py), checked against hand-computed numbers."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from backend.services import fund_metrics as fm
from backend.services.funds_data import classify, parse_mfapi, parse_navall, universe_groups


def growth_series(rate: float, start="2013-01-01", end="2026-10-08", base=10.0) -> pd.Series:
    """NAV growing at exactly `rate` a year (continuous calendar-day compounding), business days only."""
    idx = pd.bdate_range(start, end)
    t = (idx - idx[0]).days / 365.25
    return pd.Series(base * (1 + rate) ** t, index=idx)


# --------------------------------------------------------------- returns
def test_trailing_returns_total_and_annualised():
    s = growth_series(0.10)
    tr = fm.trailing_returns(s)
    for label, years in (("1Y", 1), ("3Y", 3), ("5Y", 5), ("10Y", 10)):
        assert tr[label]["cagr"] == pytest.approx(0.10, abs=2e-3), label
        assert tr[label]["total"] == pytest.approx(1.1 ** years - 1, rel=5e-3), label
    assert tr["6M"]["cagr"] is None                       # under a year: absolute only
    assert tr["6M"]["total"] == pytest.approx(1.1 ** 0.5 - 1, abs=2e-3)
    assert tr["MAX"]["since"] == "2013-01-01" and tr["MAX"]["years"] > 13.7


def test_trailing_returns_need_enough_history():
    s = growth_series(0.10, start="2023-01-02")
    tr = fm.trailing_returns(s)
    assert tr["3Y"] is not None and tr["5Y"] is None and tr["10Y"] is None


def test_holiday_rule_uses_the_previous_nav():
    s = pd.Series([100.0, 110.0], index=pd.to_datetime(["2025-12-31", "2026-01-02"]))
    assert fm.nav_asof(s, "2026-01-01") == 100.0
    assert fm.nav_asof(s, "2025-12-30") is None


def test_calendar_returns_and_ytd():
    s = pd.Series([100, 120, 90, 99, 108.9],
                  index=pd.to_datetime(["2023-12-29", "2024-12-31", "2025-06-30", "2025-12-31", "2026-10-08"]))
    cr = fm.calendar_returns(s, [2023, 2024, 2025, 2026])
    assert cr[2023] is None                               # fund did not exist for the whole of 2023
    assert cr[2024] == pytest.approx(0.20)
    assert cr[2025] == pytest.approx(99 / 120 - 1)
    assert cr[2026] == pytest.approx(0.10)                # year to date
    assert fm.last_n_years(date(2026, 10, 8), 10) == list(range(2016, 2027))


def test_cagr_example_from_the_page():
    # +100% over 5 years is 14.87% a year (1.1487^5 = 2)
    assert fm.cagr(1.0, 5) == pytest.approx(0.1487, abs=1e-4)
    assert fm.cagr(-1.0, 5) is None and fm.growth_of(10000, 1.59) == pytest.approx(25900)


# ------------------------------------------------------------------ risk
def test_drawdown_with_dates_and_recovery():
    s = pd.Series([100, 150, 75, 120, 160, 150.0], index=pd.bdate_range("2024-01-01", periods=6))
    dd = fm.drawdown_stats(s, None)
    assert dd["max_drawdown"] == pytest.approx(-0.5)
    assert (dd["peak"], dd["trough"], dd["recovered"]) == ("2024-01-02", "2024-01-03", "2024-01-05")
    assert dd["current"] == pytest.approx(150 / 160 - 1)


def test_risk_and_relative_statistics():
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2022-01-03", periods=800)
    rb = rng.normal(0.0005, 0.01, len(idx))
    bench = pd.Series(100 * np.cumprod(1 + rb), index=idx)
    same = fm.relative_stats(bench, bench, rf=0.06)
    assert same["beta"] == pytest.approx(1.0) and same["alpha"] == pytest.approx(0.0, abs=1e-9)
    assert same["tracking_error"] == pytest.approx(0.0, abs=1e-12) and same["r_squared"] == pytest.approx(1.0)
    lev = pd.Series(100 * np.cumprod(1 + 2 * rb), index=idx)          # twice the benchmark's daily moves
    rel = fm.relative_stats(lev, bench, rf=0.0)
    assert rel["beta"] == pytest.approx(2.0, abs=1e-6)
    assert rel["up_capture"] > 1.8 and rel["down_capture"] > 1.8
    risk = fm.risk_stats(bench, rf=0.06)
    assert risk["volatility"] == pytest.approx(0.01 * np.sqrt(252), rel=0.08)
    assert risk["years"] == pytest.approx(3.0, abs=0.05)
    assert fm.risk_stats(bench.iloc[:100], rf=0.06) == {}            # needs about a year


def test_clean_nav_drops_spikes_and_rescales_unit_changes():
    idx = pd.bdate_range("2024-01-01", periods=8)
    spike = pd.Series([10, 10.1, 101.0, 10.2, 10.3, 10.2, 10.4, 10.5], index=idx)     # mistyped NAV
    c = fm.clean_nav(spike)
    assert len(c) == 7 and c.max() < 11
    jump = pd.Series([10, 10.1, 10.2, 1020.0, 1030.0, 1040.0, 1035.0, 1045.0], index=idx)  # face value x100
    c = fm.clean_nav(jump)
    assert len(c) == 8 and c.iloc[-1] == 1045.0
    assert c.iloc[3] / c.iloc[2] == pytest.approx(1.0)            # no fake +10,000% day
    assert c.pct_change().abs().max() < 0.05


# ------------------------------------------------- rolling / composite / SIP
def test_rolling_and_holding_periods():
    s = growth_series(0.12)
    rc = fm.rolling_cagr(s, 3)
    assert len(rc) > 100 and rc.min() == pytest.approx(0.12, abs=3e-3) and rc.max() == pytest.approx(0.12, abs=3e-3)
    hp = fm.holding_periods(s)
    assert hp["1"]["pct_loss"] == 0 and hp["5"]["pct_beat_fd"] == 1.0
    assert hp["10"]["n"] >= 6


def test_composite_is_the_equal_weighted_average():
    idx = pd.bdate_range("2024-01-01", periods=4)
    wide = pd.DataFrame({"a": [100, 110, 121, 133.1], "b": [50, 50, 50, 50.0], "c": [10, 9, 9, 9.0]}, index=idx)
    comp = fm.composite(wide, min_funds=3)
    # day-1 returns: +10%, 0%, -10% -> average 0%; day 2: +10%, 0, 0 -> +3.33%
    assert comp.iloc[0] == 100 and comp.iloc[1] == pytest.approx(100.0)
    assert comp.iloc[2] == pytest.approx(100 * (1 + 0.1 / 3))


def test_xirr_and_sip():
    assert fm.xirr([(date(2025, 1, 1), -1000), (date(2026, 1, 1), 1100)]) == pytest.approx(0.10, abs=1e-6)
    assert fm.xirr([(date(2025, 1, 1), -1000)]) is None
    flat = pd.Series(10.0, index=pd.bdate_range("2020-01-01", "2026-10-08"))
    res = fm.sip(flat, 5000, 5)
    assert res["installments"] == 60 and res["invested"] == 300000
    assert res["value"] == pytest.approx(300000) and res["xirr"] == pytest.approx(0.0, abs=1e-6)
    grow = growth_series(0.10)
    res = fm.sip(grow, 10000, 10)
    assert res["installments"] == 120
    assert res["xirr"] == pytest.approx(0.10, abs=2e-3)               # a SIP into a steady 10% fund earns 10%
    assert res["value"] > res["invested"] and res["path"][-1]["invested"] == res["invested"]
    assert fm.sip(grow.loc["2024":], 10000, 5) is None               # not enough history


# --------------------------------------------------------------- parsers
NAVALL = """Scheme Code;ISIN Div Payout/ ISIN Growth;ISIN Div Reinvestment;Scheme Name;Net Asset Value;Date

Open Ended Schemes(Equity Scheme - Large Cap Fund)

Axis Mutual Fund

120465;INF846K01EW2;-;Axis Large Cap Fund - Direct Plan - Growth;68.12;08-Oct-2026
120466;INF846K01EX0;INF846K01EY8;Axis Large Cap Fund - Direct Plan - IDCW;21.45;08-Oct-2026

Open Ended Schemes(Equity Scheme - Small Cap Fund)

Nippon India Mutual Fund

118778;INF204K01K15;-;Nippon India Small Cap Fund - Direct Plan Growth Plan - Growth Option;201.3456;08-Oct-2026
118779;INF204K01K23;-;Nippon India Small Cap Fund - Regular Plan Growth Plan;N.A.;08-Oct-2026

Open Ended Schemes(Other Scheme - Index Funds)

UTI Mutual Fund

120716;INF789F01XA0;-;UTI Nifty 50 Index Fund - Growth Option- Direct;189.5;08-Oct-2026

Close Ended Schemes(Income)

Some Mutual Fund

999999;INF000000000;-;Some FMP Series 1 - Direct - Growth;12.3;08-Oct-2026
"""


def test_parse_navall():
    rows = parse_navall(NAVALL)
    codes = [r.code for r in rows]
    assert codes == [120465, 120466, 118778, 118779, 120716]                 # close-ended skipped
    r = rows[0]
    assert r.fund_house == "Axis Mutual Fund" and r.amfi_category == "Equity Scheme - Large Cap Fund"
    assert r.isin_growth == "INF846K01EW2" and r.isin_reinvest is None
    assert r.nav == 68.12 and r.nav_date == date(2026, 10, 8)
    assert rows[3].nav is None                                              # "N.A."
    assert rows[4].amfi_category == "Other Scheme - Index Funds" and rows[4].fund_house == "UTI Mutual Fund"


def test_parse_mfapi():
    payload = {"meta": {"scheme_code": 120716, "fund_house": "UTI Mutual Fund"},
               "data": [{"date": "08-10-2026", "nav": "189.50000"}, {"date": "07-10-2026", "nav": "188.10000"},
                        {"date": "07-10-2026", "nav": "188.10000"}, {"date": "06-10-2026", "nav": "0.00000"},
                        {"date": "bad", "nav": "1"}, {"date": "03-10-2026", "nav": "187.00000"}],
               "status": "SUCCESS"}
    meta, s = parse_mfapi(payload)
    assert meta["scheme_code"] == 120716
    assert list(s.index.strftime("%Y-%m-%d")) == ["2026-10-03", "2026-10-07", "2026-10-08"]   # ascending, cleaned
    assert s.iloc[-1] == 189.5
    with pytest.raises(ValueError):
        parse_mfapi({"meta": {}, "data": None})


@pytest.mark.parametrize("category,name,expected", [
    ("Equity Scheme - Large Cap Fund", "Axis Large Cap Fund - Direct Plan - Growth", ("Equity", "Large Cap", "direct", "growth")),
    ("Equity Scheme - Mid Cap Fund", "HDFC Mid-Cap Opportunities Fund - Growth Option", ("Equity", "Mid Cap", "regular", "growth")),
    ("Equity Scheme - Dividend Yield Fund", "ICICI Prudential Dividend Yield Equity Fund - Direct Plan - Growth",
     ("Equity", "Dividend Yield", "direct", "growth")),
    ("Equity Scheme - ELSS", "Mirae Asset ELSS Tax Saver Fund - Direct Plan - IDCW", ("Equity", "ELSS (tax saving)", "direct", "idcw")),
    ("Other Scheme - Index Funds", "ICICI Prudential Nifty 50 Index Fund - Direct Plan Cumulative Option",
     ("Index", "Index Funds", "direct", "growth")),
    ("Other Scheme - FoF Overseas", "Motilal Oswal Nasdaq 100 FOF - Direct Plan Growth", ("International", "International FoF", "direct", "growth")),
    ("Other Scheme - Index Funds", "Edelweiss CRISIL IBX 50:50 Gilt Plus SDL Apr 2037 Index Fund - Direct Plan - Growth",
     ("Debt", "Debt Index Funds", "direct", "growth")),
    ("Other Scheme - Index Funds", "Bharat Bond ETF FOF - April 2030 - Direct Plan - Growth", ("Debt", "Debt Index Funds", "direct", "growth")),
    ("Hybrid Scheme - Dynamic Asset Allocation or Balanced Advantage", "HDFC Balanced Advantage Fund - Growth Plan - Direct Plan",
     ("Hybrid", "Balanced Advantage", "direct", "growth")),
    ("Debt Scheme - Liquid Fund", "SBI Liquid Fund - Direct Plan - Daily IDCW", ("Debt", "Liquid", "direct", "idcw")),
    ("Other Scheme - Other  ETFs", "Nippon India ETF Nifty 50 BeES", ("ETF", "Other ETFs", "regular", "other")),
    ("Equity Scheme - Small Cap Fund", "XYZ Small Cap Fund - Direct - Growth - Segregated Portfolio 1", ("Equity", "Small Cap", "direct", "other")),
    # category names AMFI uses since 2026
    ("Equity Schemes - Mid Cap Fund", "Axis Midcap Fund - Direct Plan - Growth", ("Equity", "Mid Cap", "direct", "growth")),
    ("Equity Schemes - ELSS- Tax Saver Fund", "Axis ELSS Tax Saver Fund - Direct Plan - Growth Option",
     ("Equity", "ELSS (tax saving)", "direct", "growth")),
    ("Equity Schemes - Thematic Fund", "X Thematic Fund - Direct Plan - GROWTH", ("Equity", "Sectoral / Thematic", "direct", "growth")),
    ("Hybrid Schemes - Balanced Advantage Fund/ Dynamic Asset Allocation", "Y BAF - Direct Plan - Growth",
     ("Hybrid", "Balanced Advantage", "direct", "growth")),
    ("Index Funds - Equity Funds", "UTI Nifty 50 Index Fund - Direct Plan - Growth Option", ("Index", "Index Funds", "direct", "growth")),
    ("Index Funds - Debt Funds", "Z SDL Index Fund - Direct Plan - Growth", ("Debt", "Debt Index Funds", "direct", "growth")),
    ("Overseas Fund of Funds - Fund of Funds investing overseas", "Q Nasdaq 100 FOF - Direct Plan - Growth",
     ("International", "International FoF", "direct", "growth")),
    ("Income/Debt Oriented Schemes - Liquid Fund", "L Liquid Fund - Direct Plan - Growth", ("Debt", "Liquid", "direct", "growth")),
    ("Exchange Traded Funds (ETFs) - Equity ETF", "N Nifty BeES", ("ETF", "Equity ETF", "regular", "other")),
    ("Children\u2019s Fund - Childrens' Fund", "Axis Children's Fund - Direct Plan - Growth Option",
     ("Solution", "Children's", "direct", "growth")),
])
def test_classify(category, name, expected):
    c = classify(category, name)
    assert (c["group"], c["sub_category"], c["plan"], c["option"]) == expected


def test_universe_groups():
    assert universe_groups("equity") == {"Equity", "Index", "International"}
    assert "Hybrid" in universe_groups("equity_hybrid") and "Debt" not in universe_groups("equity_hybrid")
    assert "Debt" in universe_groups("all")


def test_amfi_provider_over_http(monkeypatch):
    """The live provider's HTTP path with recorded-style responses: AMFI's main
    URL fails, the portal mirror answers; mfapi.in returns a NAV history."""
    import json

    import requests

    from backend.services import funds_data as fd

    class Resp:
        def __init__(self, status, body: str):
            self.status_code, self.content = status, body.encode()

        def json(self):
            return json.loads(self.content)

    calls = []
    history = {"meta": {"scheme_code": 120716}, "status": "SUCCESS",
               "data": [{"date": "08-10-2026", "nav": "189.5"}, {"date": "07-10-2026", "nav": "188.1"}]}

    def fake_get(self, url, timeout=None):
        calls.append(url)
        if url.startswith("https://www.amfiindia.com"):
            return Resp(503, "busy")
        if url.endswith("NAVAll.txt"):
            return Resp(200, NAVALL.replace("\n\n", "\n") * 250)          # >1,000 schemes, like the real file
        return Resp(200, json.dumps(history))

    monkeypatch.setattr(requests.Session, "get", fake_get)
    monkeypatch.setattr(fd.time, "sleep", lambda s: None)
    p = fd.AmfiProvider()
    rows = p.fetch_scheme_list()
    assert len(rows) == 5 * 250 and calls[0].startswith("https://www.amfiindia.com") and "portal" in calls[-1]
    s = p.fetch_history(120716)
    assert calls[-1] == "https://api.mfapi.in/mf/120716" and list(s.values) == [188.1, 189.5]


# AMFI's format since 2026: plan and option in their own columns
NAVALL_2026 = """Scheme Code;ISIN Div Payout/ ISIN Growth;ISIN Div Reinvestment;Scheme Name;Plan;Option;Net Asset Value;Date

Open Ended Schemes(Equity Schemes - Large Cap Fund)

Aditya Birla Sun Life Mutual Fund

119528;INF209K01YY7;-;Aditya Birla Sun Life Large Cap Fund;Direct Plan;GROWTH;545.31;09-Oct-2026
119527;INF209K01YX9;INF209K01YW1;Aditya Birla Sun Life Large Cap Fund;;;87.70;09-Oct-2026
103173;INF209K01BO6;INF209K01EC5;Aditya Birla Sun Life Large Cap Fund;Regular Plan;IDCW;36.43;09-Oct-2026
"""


def test_parse_navall_with_plan_and_option_columns():
    rows = parse_navall(NAVALL_2026)
    assert [r.code for r in rows] == [119528, 119527, 103173]
    assert rows[0].name == "Aditya Birla Sun Life Large Cap Fund - Direct Plan - GROWTH"
    assert rows[0].nav == 545.31 and rows[0].nav_date == date(2026, 10, 9) and rows[0].isin_growth == "INF209K01YY7"
    assert rows[1].name == "Aditya Birla Sun Life Large Cap Fund"            # no plan / option given
    c = [classify(r.amfi_category, r.name) for r in rows]
    assert (c[0]["group"], c[0]["sub_category"], c[0]["plan"], c[0]["option"]) == ("Equity", "Large Cap", "direct", "growth")
    assert (c[2]["plan"], c[2]["option"]) == ("regular", "idcw")
