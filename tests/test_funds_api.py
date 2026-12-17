"""Mutual funds end to end (simulated AMFI data): refresh pipeline, rankings,
the Large vs Mid vs Small comparison, fund pages, SIP calculator, helpers."""

from datetime import date, datetime, timedelta

import pytest

from backend.services import funds as fsvc
from backend.services import market_hours as mh


def ok(r, code=200):
    assert r.status_code == code, r.text
    return r.json()


@pytest.fixture(scope="module")
def funds_ready(client, ctx):
    """Run the fund pipeline once (synchronously) for this module."""
    if not ctx.funds.summary():
        r = client.get("/api/funds/top")
        assert r.status_code == 503 and "message" in r.json()["detail"]
        report = ctx.funds.refresh()
        assert report["universe"] >= 140 and report["failed"] == 0
    return ctx.funds


def test_status(client, funds_ready):
    st = ok(client.get("/api/funds/status"))
    assert st["ready"] and st["provider"] == "synthetic" and not st["stale"]
    assert st["universe"] >= 140 and st["with_history"] == st["universe"]
    assert st["plan"] == "direct" and "not investment advice" in st["disclaimer"]


def test_top_100_ranking_and_filters(client, funds_ready):
    data = ok(client.get("/api/funds/top"))
    rows = data["rows"]
    assert 0 < len(rows) <= 100 and data["sort"] == "cagr_3y"
    vals = [r["cagr"]["3Y"] for r in rows]
    assert vals == sorted(vals, reverse=True) and [r["pos"] for r in rows] == list(range(1, len(rows) + 1))
    assert all(r["plan"] == "direct" for r in rows)
    assert len(data["years"]) == 11                                         # 10 calendar years + YTD
    small = ok(client.get("/api/funds/top?sub=Small%20Cap&sort=cagr_10y"))["rows"]
    assert small and all(r["sub"] == "Small Cap" for r in small)
    assert [r["cagr"]["10Y"] for r in small] == sorted((r["cagr"]["10Y"] for r in small), reverse=True)
    idx = ok(client.get("/api/funds/top?group=Index&limit=5"))["rows"]
    assert len(idx) == 5 and all(r["group"] == "Index" for r in idx)
    vol = ok(client.get("/api/funds/top?sort=volatility&group=Equity"))["rows"]
    assert [r["vol"] for r in vol] == sorted(r["vol"] for r in vol)         # lowest volatility first
    dd = ok(client.get("/api/funds/top?sort=max_dd&group=Equity"))["rows"]
    assert [r["max_dd"] for r in dd] == sorted((r["max_dd"] for r in dd), reverse=True)  # smallest fall first
    house = rows[0]["house"]
    assert all(r["house"] == house for r in ok(client.get(f"/api/funds/top?house={house}"))["rows"])
    hit = ok(client.get("/api/funds/top?q=nifty%20midcap&group=all"))["rows"]
    assert hit and all("midcap" in r["full_name"].lower() for r in hit)
    assert client.get("/api/funds/top?sort=bogus").status_code == 400
    for r in rows:
        rk = r["rank"].get("3Y")
        assert rk and 1 <= rk[0] <= rk[1] and r["quartile"]["3Y"] in (1, 2, 3, 4)


def test_categories_and_houses(client, funds_ready):
    cats = ok(client.get("/api/funds/categories"))
    subs = {c["sub"] for c in cats}
    assert {"Large Cap", "Mid Cap", "Small Cap", "Index Funds", "Flexi Cap"} <= subs
    assert cats[0]["group"] == "Equity" and all(c["n"] > 0 for c in cats)
    assert ok(client.get("/api/funds/houses"))


def test_large_mid_small_comparison(client, funds_ready):
    cmp = ok(client.get("/api/funds/compare"))
    caps = cmp["caps"]
    assert [c["key"] for c in caps] == ["Large Cap", "Mid Cap", "Small Cap"]
    for c in caps:
        avg = c["average"]
        cagr10 = avg["cagr"]["10Y"]
        # the headline number and the end of the growth chart are the same thing
        assert avg["growth"][0][1] == pytest.approx(10000, rel=1e-3)
        assert avg["growth"][-1][1] == pytest.approx(10000 * (1 + cagr10) ** 10, rel=5e-3)
        assert len(avg["growth"]) >= 115 and set(avg["holding"]) == {"1", "3", "5", "7", "10"}
        assert avg["drawdown"]["max_drawdown"] < 0 and avg["sip"]["installments"] == 120
        assert len(avg["years"]) == 11 and c["n_funds"] >= 3 and len(c["top"]) <= 5
        assert c["spread"]["5Y"]["worst"] <= c["median"]["cagr"]["5Y"] <= c["spread"]["5Y"]["best"]
    # small caps: deeper falls than large caps (true in the simulated history, as in the real one)
    assert caps[2]["average"]["drawdown"]["max_drawdown"] < caps[0]["average"]["drawdown"]["max_drawdown"]
    assert len(cmp["insights"]) >= 4 and all(i["title"] and i["text"] for i in cmp["insights"])
    assert [g["key"] for g in cmp["guide"]] == ["Large Cap", "Mid Cap", "Small Cap", "Mix"]
    assert "not investment advice" in cmp["disclaimer"]


def test_benchmarks_are_plain_index_funds(funds_ready):
    b = funds_ready.summary()["benchmarks"]
    assert {"NIFTY 50", "NIFTY Midcap 150", "NIFTY Smallcap 250"} <= set(b)
    assert "Nifty 50 Index" in b["NIFTY 50"]["name"] and "Next" not in b["NIFTY 50"]["name"]
    assert "Smallcap 250" in b["NIFTY Smallcap 250"]["name"]


def test_fund_page(client, funds_ready):
    code = ok(client.get("/api/funds/top?sub=Small%20Cap&sort=cagr_5y&limit=1"))["rows"][0]["code"]
    d = ok(client.get(f"/api/funds/{code}"))
    s = d["series"]
    assert len(s["dates"]) == len(s["nav"]) == len(s["benchmark"]) == len(s["category"]) > 2000
    assert d["benchmark"]["key"] == "NIFTY Smallcap 250" and d["category"]["name"] == "Small Cap"
    t = {r["period"]: r for r in d["trailing"]}
    assert t["10Y"]["growth_10k"] == pytest.approx(10000 * (1 + t["10Y"]["total"]))
    assert t["10Y"]["cagr"] == pytest.approx((1 + t["10Y"]["total"]) ** 0.1 - 1, rel=1e-3)
    assert t["6M"]["cagr"] is None and t["1Y"]["cagr"] == pytest.approx(t["1Y"]["total"], rel=1e-9)
    assert len(d["calendar"]) == 11 and d["calendar"][-1]["ytd"]
    for c in d["calendar"]:
        if c["fund"] is not None:
            assert 1 <= c["rank"] <= c["n"]
    tops = [r["cagr"]["3Y"] for r in d["peers"]["top"]]
    assert tops == sorted(tops, reverse=True) and d["peers"]["position"] >= 1
    assert d["sip"]["years"] == 10 and d["sip"]["xirr"] is not None and d["sip"]["benchmark"]
    assert d["holding"]["3"]["n"] > 50 and d["rolling"]["summary"]["n"] == len(d["rolling"]["fund"])
    assert client.get("/api/funds/12345678").status_code == 404


def test_sip_endpoint(client, funds_ready):
    code = ok(client.get("/api/funds/top?sub=Large%20Cap&limit=1"))["rows"][0]["code"]
    r = ok(client.get(f"/api/funds/{code}/sip?amount=5000&years=3"))
    assert r["installments"] == 36 and r["invested"] == 180000
    assert r["value"] == pytest.approx(r["invested"] * (1 + r["gain_pct"]))
    assert client.get(f"/api/funds/{code}/sip?amount=50&years=3").status_code == 422
    assert client.get(f"/api/funds/{code}/sip?amount=5000&years=40").status_code == 422


def test_daily_nav_append_and_gap_detection(funds_ready):
    svc = funds_ready
    code = svc.rows()[0]["code"]
    s = svc.load_nav(code)
    last = s.index[-1].date()
    nxt = (last + timedelta(days=3)).isoformat()
    try:
        need = svc._append_latest({code: (123.45, nxt, last.isoformat()),           # 3-day gap -> appended
                                   1: (10.0, nxt, None),                           # no history -> download
                                   2: (10.0, (last + timedelta(days=30)).isoformat(), last.isoformat())},  # long gap
                                  full=False)
        assert sorted(need) == [1, 2]
        assert svc.load_nav(code).iloc[-1] == 123.45
    finally:
        svc.store_history(code, s)                                                   # restore


def test_helpers():
    assert fsvc.short_name("Parag Parikh Flexi Cap Fund - Direct Plan - Growth") == "Parag Parikh Flexi Cap Fund"
    assert fsvc.short_name("quant Small Cap Fund - Growth Option - Direct Plan") == "quant Small Cap Fund"
    assert fsvc.short_name("Aditya Birla Sun Life Frontline Equity Fund-Direct Plan-Growth") == \
        "Aditya Birla Sun Life Frontline Equity Fund"
    assert fsvc.short_name("HDFC Mid-Cap Opportunities Fund - Growth Option - Direct Plan") == \
        "HDFC Mid-Cap Opportunities Fund"
    assert fsvc.short_house("Axis Mutual Fund") == "Axis"
    assert fsvc.fmt_inr(25900) == "₹25,900" and fsvc.fmt_inr(1234567) == "₹12.35 lakh"
    assert fsvc.fmt_inr(13500000) == "₹1.35 crore" and fsvc.fmt_inr(1200000) == "₹12.00 lakh"
    ist = mh.IST
    assert fsvc.expected_nav_date(datetime(2026, 10, 9, 20, 0, tzinfo=ist)) == date(2026, 10, 8)
    assert fsvc.expected_nav_date(datetime(2026, 10, 9, 23, 30, tzinfo=ist)) == date(2026, 10, 9)
    assert fsvc.expected_nav_date(datetime(2026, 10, 10, 12, 0, tzinfo=ist)) == date(2026, 10, 9)   # Saturday
    assert fsvc.expected_nav_date(datetime(2026, 10, 2, 23, 30, tzinfo=ist)) == date(2026, 10, 1)   # holiday


def test_pages_are_served(client):
    for page in ("/nifty.html", "/funds.html", "/fund.html", "/assets/js/pages/funds.js", "/assets/js/pages/fund.js",
                 "/assets/js/pages/nifty.js", "/assets/js/core/marketboard.js"):
        assert client.get(page).status_code == 200, page
