from datetime import date, datetime

from backend.services import market_hours as mh


def test_nyse_holidays_2026():
    expected = {
        date(2026, 1, 1), date(2026, 1, 19), date(2026, 2, 16), date(2026, 4, 3), date(2026, 5, 25),
        date(2026, 6, 19), date(2026, 7, 3), date(2026, 9, 7), date(2026, 11, 26), date(2026, 12, 25),
    }
    assert set(mh.holidays(2026)) == expected


def test_observance_rules():
    # 2027: Juneteenth (Sat) -> Fri 18th, July 4 (Sun) -> Mon 5th, Christmas (Sat) -> Fri 24th
    h = mh.holidays(2027)
    assert date(2027, 6, 18) in h and date(2027, 7, 5) in h and date(2027, 12, 24) in h
    # New Year's Day on a Saturday is NOT observed on the Friday before
    assert date(2021, 12, 31) not in mh.holidays(2021)
    assert date(2025, 1, 9) in mh.holidays(2025)          # special closure


def test_early_closes():
    assert mh.early_closes(2026) == frozenset({date(2026, 11, 27), date(2026, 12, 24)})
    assert date(2025, 7, 3) in mh.early_closes(2025)


def test_market_status_phases():
    ny = mh.NY
    assert mh.market_status(datetime(2026, 9, 30, 10, 0, tzinfo=ny))["state"] == "open"
    assert mh.market_status(datetime(2026, 9, 30, 8, 0, tzinfo=ny))["state"] == "pre"
    assert mh.market_status(datetime(2026, 9, 30, 17, 0, tzinfo=ny))["state"] == "post"
    assert mh.market_status(datetime(2026, 10, 3, 12, 0, tzinfo=ny))["state"] == "closed"     # Saturday
    st = mh.market_status(datetime(2026, 11, 27, 14, 0, tzinfo=ny))                            # early close
    assert st["state"] == "post" and st["early_close"]


def test_trading_day_helpers():
    assert mh.next_trading_day(date(2026, 7, 2)) == date(2026, 7, 6)      # skips holiday + weekend
    days = mh.trading_days_after(date(2026, 12, 23), 3)
    assert days == [date(2026, 12, 24), date(2026, 12, 28), date(2026, 12, 29)]
    assert mh.last_completed_session(datetime(2026, 9, 30, 12, 0, tzinfo=mh.NY)) == date(2026, 9, 29)
    assert mh.last_completed_session(datetime(2026, 9, 30, 16, 5, tzinfo=mh.NY)) == date(2026, 9, 30)
