from datetime import date

import pandas as pd
import pytest

from backend.services.ledger import LedgerError, TxInput, replay, timeline


def T(kind, d, sym=None, q=0.0, p=0.0, fees=0.0, amount=0.0, i=None):
    return TxInput(kind=kind, trade_date=date.fromisoformat(d), symbol=sym, quantity=q, price=p, fees=fees,
                   amount=amount, id=i)


def test_average_cost_and_realized_pnl():
    txs = [T("DEPOSIT", "2024-01-02", amount=10_000, i=1),
           T("BUY", "2024-01-02", "AAA", 10, 100, fees=1, i=2),
           T("BUY", "2024-02-01", "AAA", 10, 120, fees=1, i=3),
           T("SELL", "2024-03-01", "AAA", 5, 130, fees=1, i=4)]
    st = replay(txs)
    p = st.positions["AAA"]
    avg = (1000 + 1 + 1200 + 1) / 20
    assert p.quantity == pytest.approx(15)
    assert p.avg_cost == pytest.approx(avg)
    assert st.realized_pnl == pytest.approx(5 * 130 - 1 - 5 * avg)
    assert st.cash == pytest.approx(10_000 - 1001 - 1201 + 649)


def test_oversell_and_overspend_are_rejected():
    with pytest.raises(LedgerError, match="Cannot sell"):
        replay([T("DEPOSIT", "2024-01-02", amount=1000, i=1), T("BUY", "2024-01-02", "A", 1, 10, i=2),
                T("SELL", "2024-01-03", "A", 2, 10, i=3)])
    with pytest.raises(LedgerError, match="Insufficient cash"):
        replay([T("DEPOSIT", "2024-01-02", amount=100, i=1), T("BUY", "2024-01-02", "A", 20, 10, i=2)])


def test_backdated_trade_cannot_break_later_history():
    txs = [T("DEPOSIT", "2024-01-02", amount=1000, i=1), T("BUY", "2024-01-03", "A", 10, 50, i=2),
           T("SELL", "2024-03-01", "A", 10, 60, i=3)]
    replay(txs)                                                       # valid
    with pytest.raises(LedgerError):
        replay(txs + [T("SELL", "2024-02-01", "A", 5, 55, i=4)])     # makes the March sell an oversell


def test_split_adjustment():
    # 10 shares at $500 bought before a 4:1 split -> 40 shares at $125 in today's units
    splits = {"A": [(date(2024, 6, 10), 4.0)]}
    txs = [T("DEPOSIT", "2024-01-02", amount=10_000, i=1), T("BUY", "2024-01-02", "A", 10, 500, i=2),
           T("SELL", "2024-07-01", "A", 8, 130, i=3)]               # sold 8 post-split shares
    st = replay(txs, splits)
    assert st.positions["A"].quantity == pytest.approx(32)
    assert st.positions["A"].avg_cost == pytest.approx(125)


def test_auto_dividends_only_for_holders_before_ex_date():
    divs = {"A": [(date(2024, 3, 1), 0.5), (date(2024, 6, 3), 0.5)]}
    txs = [T("DEPOSIT", "2024-01-02", amount=10_000, i=1), T("BUY", "2024-03-01", "A", 100, 10, i=2),   # bought ON ex-date
           T("SELL", "2024-06-03", "A", 100, 11, i=3)]                                                    # sold ON ex-date
    st = replay(txs, dividends=divs)
    assert st.dividends == pytest.approx(50)            # only the June dividend (held at the prior close)
    assert len(st.auto_dividends) == 1


def test_timeline_rolls_weekend_events_forward():
    grid = pd.DatetimeIndex(["2024-01-05", "2024-01-08", "2024-01-09"])
    txs = [T("DEPOSIT", "2024-01-06", amount=500, i=1),     # Saturday -> Monday
           T("BUY", "2024-01-09", "A", 2, 100, i=2)]
    qty, cash, flow = timeline(txs, grid)
    assert list(cash) == [0.0, 500.0, 300.0]
    assert list(flow) == [0.0, 500.0, 0.0]
    assert list(qty["A"]) == [0.0, 0.0, 2.0]
