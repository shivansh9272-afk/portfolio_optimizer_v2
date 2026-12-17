"""End-to-end API tests (synthetic market, demo portfolio, tiny trained LSTM)."""

import time

import pytest


def ok(r, code=200):
    assert r.status_code == code, r.text
    return r.json()


def test_status_and_settings(client):
    st = ok(client.get("/api/status"))
    assert st["data_mode"] == "synthetic" and st["model"]["has_model"]
    prefs = ok(client.put("/api/settings", json={"max_weight": 0.3}))
    assert prefs["max_weight"] == 0.3
    r = client.put("/api/settings", json={"max_weight": 5})
    assert r.status_code == 400 and "between" in r.json()["detail"]
    ok(client.put("/api/settings", json={"max_weight": 0.2}))


def test_pages_are_served(client):
    for page in ("/", "/markets.html", "/stock.html", "/portfolio.html", "/analytics.html", "/transactions.html",
                 "/watchlist.html", "/settings.html", "/assets/js/core/ui.js", "/assets/vendor/chart.umd.min.js"):
        assert client.get(page).status_code == 200, page


def test_portfolio_endpoints(client):
    s = ok(client.get("/api/portfolio/summary"))
    assert s["total_value"] > 0 and s["net_contributions"] == 115_000
    h = ok(client.get("/api/portfolio/holdings"))
    total = sum(p["value"] for p in h["positions"]) + h["cash"]
    assert total == pytest.approx(h["total_value"])
    assert sum(p["weight"] for p in h["positions"]) + h["cash"] / h["total_value"] == pytest.approx(1.0)
    hist = ok(client.get("/api/portfolio/history?range=ALL"))
    assert hist["twr"][0] == pytest.approx(1.0) and len(hist["dates"]) > 400
    ok(client.get("/api/portfolio/history?range=1D"))
    risk = ok(client.get("/api/portfolio/risk"))
    rc = sum(x["contribution"] for x in risk["ex_ante"]["risk_contributions"])
    assert rc == pytest.approx(1.0, abs=1e-6)
    proj = ok(client.get("/api/portfolio/projection?days=63"))
    assert len(proj["dates"]) == 63 and proj["summary"]["prob_gain"] > 0
    ins = ok(client.get("/api/portfolio/insights"))
    assert 0 <= ins["diversification_score"] <= 100


def test_transaction_validation_and_delete(client):
    bad = client.post("/api/transactions", json={"kind": "SELL", "symbol": "AAPL", "quantity": 10_000, "trade_date": "2025-01-06"})
    assert bad.status_code == 400 and "Cannot sell" in bad.json()["detail"]
    broke = client.post("/api/transactions", json={"kind": "BUY", "symbol": "MSFT", "quantity": 1e6, "trade_date": "2025-01-06"})
    assert broke.status_code == 400 and "Insufficient cash" in broke.json()["detail"]
    fut = client.post("/api/transactions", json={"kind": "DEPOSIT", "amount": 10, "trade_date": "2099-01-01"})
    assert fut.status_code == 400
    tx = ok(client.post("/api/transactions", json={"kind": "BUY", "symbol": "KO", "quantity": 3, "trade_date": "2025-06-02"}), 201)
    assert tx["price"] > 0                                     # filled from the historical close
    rows = ok(client.get("/api/transactions?symbol=KO"))["rows"]
    assert any(r["id"] == tx["id"] for r in rows)
    ok(client.delete(f"/api/transactions/{tx['id']}"))
    # deleting the first deposit would make every later buy unfunded
    first_dep = min((r for r in ok(client.get("/api/transactions?kind=DEPOSIT"))["rows"]), key=lambda r: r["trade_date"])
    r = client.delete(f"/api/transactions/{first_dep['id']}")
    assert r.status_code == 400


def test_market_endpoints(client):
    ov = ok(client.get("/api/market/overview"))
    assert {t["symbol"] for t in ov["tape"]} >= {"^GSPC", "^IXIC"}
    cons = ok(client.get("/api/market/constituents?index=ndx100"))["rows"]
    assert len(cons) > 90
    hm = ok(client.get("/api/market/heatmap?index=sp500"))
    assert hm["sectors"] and hm["sectors"][0]["stocks"]
    ok(client.get("/api/market/movers?index=sp500&n=5"))
    for rng in ("1D", "1M", "YTD", "MAX"):
        pts = ok(client.get(f"/api/history/AAPL?range={rng}"))["points"]
        # 1D = today's session so far: right after the (simulated) open it has only a bar or two
        assert len(pts) >= (1 if rng == "1D" else 6), rng
    assert client.get("/api/history/AAPL?range=7Q").status_code == 400
    sec = ok(client.get("/api/security/MSFT"))
    assert sec["stats"]["sma200"] > 0
    assert ok(client.get("/api/search?q=micro"))
    assert client.get("/api/security/NOPE123").status_code == 404


def test_model_and_forecasts(client):
    st = ok(client.get("/api/model/status"))
    assert st["has_model"] and "oos" in st["latest"]["metrics"]
    top = ok(client.get("/api/forecast/top?index=all&n=5"))
    assert len(top["top"]) == 5 and top["top"][0]["score"] >= top["top"][-1]["score"]
    f = ok(client.get("/api/forecast/AAPL?horizon=1M"))
    assert len(f["dates"]) == 21
    p = f["percentiles"]
    assert p["p5"][-1] <= p["p50"][-1] <= p["p95"][-1]
    d = f["decomposition"]
    assert d["expected_return_ann"] == pytest.approx(d["risk_free"] + d["market_premium"] + d["alpha_annualized"])
    assert d["expected_return_1y"] == pytest.approx(d["risk_free"] + d["market_premium"] + d["alpha_1y"])
    assert abs(d["alpha_1y"]) <= abs(d["alpha_annualized"]) + 1e-12          # a fading view never beats x12
    assert 0 <= st["latest"]["metrics"]["score_persistence"] <= 0.95
    idx = ok(client.get("/api/forecast/^GSPC?horizon=3M"))
    assert idx["decomposition"]["alpha_horizon"] == 0


def test_optimizer_backtest_and_rebalance(client):
    o = ok(client.post("/api/analytics/optimize", json={"universe": "custom", "symbols": ["AAPL", "MSFT", "JPM", "XOM", "JNJ", "KO"],
                                                          "max_weight": 0.3}))
    assert sum(o["weights"].values()) == pytest.approx(1.0) and max(o["weights"].values()) <= 0.3 + 1e-6
    assert o["frontier"] and o["max_sharpe"]["sharpe"] >= o["equal_weight"]["sharpe"] - 1e-9
    bt = ok(client.post("/api/analytics/backtest", json={"universe": "sp500_top", "top_n": 10}))
    assert bt["n_rebalances"] >= 6 and "S&P 500 (SPY)" in bt["metrics"]
    corr = ok(client.post("/api/analytics/correlation", json={"universe": "holdings"}))
    assert len(corr["matrix"]) == len(corr["symbols"])
    pv = ok(client.post("/api/portfolio/rebalance/preview", json={"targets": o["weights"], "cash_reserve": 0.02}))
    assert pv["cash_after"] >= -0.01
    before = ok(client.get("/api/portfolio/summary"))["total_value"]
    ok(client.post("/api/portfolio/rebalance/execute", json={"trades": [
        {"symbol": t["symbol"], "side": t["side"], "quantity": t["quantity"], "price": t["price"]} for t in pv["trades"]]}))
    after = ok(client.get("/api/portfolio/summary"))
    assert after["total_value"] == pytest.approx(before, rel=0.01)     # trading at market doesn't change value
    ok(client.post("/api/demo/reset"))                                  # restore the demo ledger


def test_watchlist_and_alerts(client):
    ok(client.post("/api/watchlist", json={"symbol": "IBM"}), 201)
    assert client.post("/api/watchlist", json={"symbol": "IBM"}).status_code == 409
    wl = ok(client.get("/api/watchlist"))
    assert any(w["symbol"] == "IBM" for w in wl)
    ok(client.delete("/api/watchlist/IBM"))
    a = ok(client.post("/api/alerts", json={"symbol": "AAPL", "condition": "ABOVE", "threshold": 1.0}), 201)
    # the price is far above $1, so the alert fires on the next quote update
    deadline = time.time() + 10
    fired = False
    while time.time() < deadline and not fired:
        fired = any(x["id"] == a["id"] and not x["active"] for x in ok(client.get("/api/alerts")))
        time.sleep(0.5)
    assert fired
    ok(client.delete(f"/api/alerts/{a['id']}"))


def test_websocket_streams_quotes(client):
    with client.websocket_connect("/ws/quotes") as ws:
        hello = ws.receive_json()
        assert hello["type"] == "hello"
        ws.send_json({"action": "subscribe", "symbols": ["AAPL", "^GSPC"]})
        seen = set()
        for _ in range(30):
            msg = ws.receive_json()
            if msg["type"] == "quotes":
                seen |= set(msg["data"])
            if {"AAPL", "^GSPC"} <= seen:
                break
        assert {"AAPL", "^GSPC"} <= seen


def test_export_import_roundtrip(client):
    data = ok(client.get("/api/export"))
    n = len(data["transactions"])
    res = ok(client.post("/api/import", content=__import__("json").dumps(data)))
    assert res["transactions"] == n
    bad = client.post("/api/import", content='{"transactions":[{"kind":"SELL","symbol":"AAPL","quantity":5,"price":1,"trade_date":"2024-01-02"}]}')
    assert bad.status_code == 400


def test_import_rejects_malformed_files_without_changing_anything(client):
    before = ok(client.get("/api/export"))
    for body in ('{"transactions": [{"kind": "BUY"}]}',                                   # no date
                 '{"transactions": [{"kind": "SWAP", "trade_date": "2024-01-02"}]}',     # unknown kind
                 '{"transactions": ["oops"]}',
                 '{"transactions": [], "alerts": [{"symbol": "AAPL", "condition": "SIDEWAYS", "threshold": 1}]}',
                 '{"transactions": [{"kind": "BUY", "symbol": "AAPL", "quantity": 1, "price": 0, "trade_date": "2024-01-02"}]}',
                 'not json'):
        r = client.post("/api/import", content=body)
        assert r.status_code == 400, (body, r.text)
    after = ok(client.get("/api/export"))
    assert after["transactions"] == before["transactions"] and after["watchlist"] == before["watchlist"]
