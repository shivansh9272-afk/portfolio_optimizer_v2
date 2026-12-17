"""
market_hours.py
---------------
NYSE / NASDAQ trading calendar, computed from the exchange's published rules
so it works for any year without a data download:

* Regular session 09:30-16:00 America/New_York, Mon-Fri.
* Pre-market 04:00-09:30, after-hours 16:00-20:00.
* Holidays: New Year's Day, MLK Day, Presidents' Day, Good Friday, Memorial Day,
  Juneteenth (since 2022), Independence Day, Labor Day, Thanksgiving, Christmas.
  A Saturday holiday is observed the Friday before (except New Year's Day), a
  Sunday holiday the Monday after.
* 13:00 early closes: July 3 (when July 4 is Tue-Fri), the day after
  Thanksgiving, and Christmas Eve (Mon-Thu).

Unscheduled closures (e.g. a national day of mourning) can't be predicted, so
the live quote feed's own `marketState` takes precedence when available.
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta
from functools import lru_cache
from zoneinfo import ZoneInfo

NY = ZoneInfo("America/New_York")

REGULAR_OPEN = time(9, 30)
REGULAR_CLOSE = time(16, 0)
EARLY_CLOSE = time(13, 0)
PRE_OPEN = time(4, 0)
POST_CLOSE = time(20, 0)

# Closures that don't follow the rules above.
SPECIAL_CLOSURES = {
    date(2018, 12, 5): "National Day of Mourning (G.H.W. Bush)",
    date(2025, 1, 9): "National Day of Mourning (J. Carter)",
}


def _easter(year: int) -> date:
    """Gregorian Easter Sunday (Anonymous Gregorian algorithm)."""
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = ((h + l - 7 * m + 114) % 31) + 1
    return date(year, month, day)


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    """n-th given weekday (Mon=0) of a month; n=-1 means the last one."""
    if n > 0:
        d = date(year, month, 1)
        d += timedelta(days=(weekday - d.weekday()) % 7)
        return d + timedelta(weeks=n - 1)
    nxt = date(year + (month == 12), month % 12 + 1, 1)
    d = nxt - timedelta(days=1)
    return d - timedelta(days=(d.weekday() - weekday) % 7)


def _observed(d: date, allow_friday: bool = True) -> date | None:
    if d.weekday() == 5:  # Saturday -> Friday
        return d - timedelta(days=1) if allow_friday else None
    if d.weekday() == 6:  # Sunday -> Monday
        return d + timedelta(days=1)
    return d


@lru_cache(maxsize=64)
def holidays(year: int) -> dict[date, str]:
    """All full-day NYSE closures in `year`."""
    out: dict[date, str] = {}

    def add(d: date | None, name: str) -> None:
        if d is not None and d.year == year:
            out[d] = name

    add(_observed(date(year, 1, 1), allow_friday=False), "New Year's Day")
    # New Year's Day of *next* year observed on Friday Dec 31? NYSE does not do this.
    add(_nth_weekday(year, 1, 0, 3), "Martin Luther King Jr. Day")
    add(_nth_weekday(year, 2, 0, 3), "Presidents' Day")
    add(_easter(year) - timedelta(days=2), "Good Friday")
    add(_nth_weekday(year, 5, 0, -1), "Memorial Day")
    if year >= 2022:
        add(_observed(date(year, 6, 19)), "Juneteenth")
    add(_observed(date(year, 7, 4)), "Independence Day")
    add(_nth_weekday(year, 9, 0, 1), "Labor Day")
    add(_nth_weekday(year, 11, 3, 4), "Thanksgiving Day")
    add(_observed(date(year, 12, 25)), "Christmas Day")
    for d, name in SPECIAL_CLOSURES.items():
        add(d, name)
    return out


@lru_cache(maxsize=64)
def early_closes(year: int) -> frozenset[date]:
    days = set()
    jul4 = date(year, 7, 4)
    if jul4.weekday() in (1, 2, 3, 4):           # July 4 on Tue-Fri -> July 3 closes at 13:00
        days.add(date(year, 7, 3))
    days.add(_nth_weekday(year, 11, 3, 4) + timedelta(days=1))  # day after Thanksgiving
    dec24 = date(year, 12, 24)
    if dec24.weekday() in (0, 1, 2, 3):
        days.add(dec24)
    return frozenset(d for d in days if is_trading_day(d))


def is_trading_day(d: date) -> bool:
    return d.weekday() < 5 and d not in holidays(d.year)


def next_trading_day(d: date) -> date:
    d += timedelta(days=1)
    while not is_trading_day(d):
        d += timedelta(days=1)
    return d


def previous_trading_day(d: date) -> date:
    d -= timedelta(days=1)
    while not is_trading_day(d):
        d -= timedelta(days=1)
    return d


def trading_days_after(start: date, n: int) -> list[date]:
    """The next `n` trading days strictly after `start` (used for projections)."""
    out, d = [], start
    while len(out) < n:
        d = next_trading_day(d)
        out.append(d)
    return out


def last_completed_session(now: datetime | None = None) -> date:
    """Most recent trading day whose regular session has closed."""
    now = (now or datetime.now(NY)).astimezone(NY)
    d = now.date()
    if is_trading_day(d):
        close = EARLY_CLOSE if d in early_closes(d.year) else REGULAR_CLOSE
        if now.time() >= close:
            return d
    return previous_trading_day(d)


def session_bounds(d: date) -> tuple[datetime, datetime]:
    close = EARLY_CLOSE if d in early_closes(d.year) else REGULAR_CLOSE
    return datetime.combine(d, REGULAR_OPEN, NY), datetime.combine(d, close, NY)


def market_status(now: datetime | None = None) -> dict:
    """Current market phase: 'open', 'pre', 'post' or 'closed', plus next open/close."""
    now = (now or datetime.now(NY)).astimezone(NY)
    today = now.date()
    state = "closed"
    reason = None
    if is_trading_day(today):
        open_dt, close_dt = session_bounds(today)
        if open_dt <= now < close_dt:
            state = "open"
        elif datetime.combine(today, PRE_OPEN, NY) <= now < open_dt:
            state = "pre"
        elif close_dt <= now < datetime.combine(today, POST_CLOSE, NY):
            state = "post"
    else:
        reason = holidays(today.year).get(today) or "Weekend"

    # next regular open / close
    if state == "open":
        next_close = session_bounds(today)[1]
        next_open = session_bounds(next_trading_day(today))[0]
    else:
        d = today if (is_trading_day(today) and now < session_bounds(today)[0]) else next_trading_day(today)
        next_open, next_close = session_bounds(d)

    labels = {"open": "Market open", "pre": "Pre-market", "post": "After hours", "closed": "Market closed"}
    return {
        "state": state,
        "label": labels[state],
        "reason": reason,
        "now_et": now.isoformat(timespec="seconds"),
        "next_open": next_open.isoformat(),
        "next_close": next_close.isoformat(),
        "early_close": today in early_closes(today.year),
    }


# Yahoo marketState values -> our states
YAHOO_STATE_MAP = {
    "REGULAR": "open",
    "PRE": "pre",
    "PREPRE": "closed",
    "POST": "post",
    "POSTPOST": "closed",
    "CLOSED": "closed",
}


# ===========================================================================
# National Stock Exchange of India (NIFTY 50 stocks and Indian indices)
# ===========================================================================
IST = ZoneInfo("Asia/Kolkata")

NSE_OPEN = time(9, 15)            # normal market 09:15-15:30 IST, Mon-Fri
NSE_CLOSE = time(15, 30)
NSE_PRE_OPEN = time(9, 0)         # pre-open call auction 09:00-09:15
NSE_POST_CLOSE = time(16, 0)      # closing session / post-close 15:40-16:00

# NSE trading holidays (equity segment) on weekdays. Unlike the NYSE, most of
# them follow the Hindu, Islamic or other lunar calendars and are announced by
# NSE each December, so they are listed here year by year. For years without
# a list the calendar falls back to "every weekday", and the live quote feed's
# own market state (Yahoo's marketState for ^NSEI) is trusted instead.
NSE_HOLIDAYS: dict[date, str] = {
    # 2025
    date(2025, 2, 26): "Mahashivratri", date(2025, 3, 14): "Holi", date(2025, 3, 31): "Id-Ul-Fitr",
    date(2025, 4, 10): "Shri Mahavir Jayanti", date(2025, 4, 14): "Dr. Baba Saheb Ambedkar Jayanti",
    date(2025, 4, 18): "Good Friday", date(2025, 5, 1): "Maharashtra Day", date(2025, 8, 15): "Independence Day",
    date(2025, 8, 27): "Ganesh Chaturthi", date(2025, 10, 2): "Mahatma Gandhi Jayanti / Dussehra",
    date(2025, 10, 21): "Diwali Laxmi Pujan", date(2025, 10, 22): "Diwali Balipratipada",
    date(2025, 11, 5): "Prakash Gurpurb Sri Guru Nanak Dev", date(2025, 12, 25): "Christmas",
    # 2026 (NSE circular, December 2025)
    date(2026, 1, 15): "Municipal elections (Maharashtra)", date(2026, 1, 26): "Republic Day",
    date(2026, 3, 3): "Holi", date(2026, 3, 26): "Shri Ram Navami", date(2026, 3, 31): "Shri Mahavir Jayanti",
    date(2026, 4, 3): "Good Friday", date(2026, 4, 14): "Dr. Baba Saheb Ambedkar Jayanti",
    date(2026, 5, 1): "Maharashtra Day", date(2026, 5, 28): "Bakri Id", date(2026, 6, 26): "Muharram",
    date(2026, 9, 14): "Ganesh Chaturthi", date(2026, 10, 2): "Mahatma Gandhi Jayanti",
    date(2026, 10, 20): "Dussehra", date(2026, 11, 10): "Diwali Balipratipada",
    date(2026, 11, 24): "Prakash Gurpurb Sri Guru Nanak Dev", date(2026, 12, 25): "Christmas",
}
NSE_HOLIDAY_YEARS = frozenset(d.year for d in NSE_HOLIDAYS)


def nse_is_trading_day(d: date) -> bool:
    return d.weekday() < 5 and d not in NSE_HOLIDAYS


class Exchange:
    """A trading venue: time zone, regular session and holiday calendar.

    Everything that depends on "is the market open / which day is today's
    session" goes through one of these, so US and Indian symbols each follow
    their own exchange (see services/regions.py for symbol -> exchange)."""

    def __init__(self, code: str, name: str, tz: ZoneInfo, open_t: time, close_t: time,
                 pre_open: time | None, post_close: time | None, trading_day, holiday_name,
                 early_close=None):
        self.code, self.name, self.tz = code, name, tz
        self.open, self.close, self.pre_open, self.post_close = open_t, close_t, pre_open, post_close
        self._is_trading_day = trading_day
        self._holiday_name = holiday_name
        self._early_close = early_close or (lambda d: None)

    def is_trading_day(self, d: date) -> bool:
        return self._is_trading_day(d)

    def next_trading_day(self, d: date) -> date:
        d += timedelta(days=1)
        while not self.is_trading_day(d):
            d += timedelta(days=1)
        return d

    def previous_trading_day(self, d: date) -> date:
        d -= timedelta(days=1)
        while not self.is_trading_day(d):
            d -= timedelta(days=1)
        return d

    def trading_days_after(self, start: date, n: int) -> list[date]:
        out, d = [], start
        while len(out) < n:
            d = self.next_trading_day(d)
            out.append(d)
        return out

    def session_bounds(self, d: date) -> tuple[datetime, datetime]:
        close = self._early_close(d) or self.close
        return datetime.combine(d, self.open, self.tz), datetime.combine(d, close, self.tz)

    def now(self) -> datetime:
        return datetime.now(self.tz)

    def today(self) -> date:
        return self.now().date()

    def last_completed_session(self, now: datetime | None = None) -> date:
        now = (now or self.now()).astimezone(self.tz)
        d = now.date()
        if self.is_trading_day(d) and now >= self.session_bounds(d)[1]:
            return d
        return self.previous_trading_day(d)

    @property
    def open_seconds(self) -> int:
        return self.open.hour * 3600 + self.open.minute * 60

    @property
    def close_seconds(self) -> int:
        return self.close.hour * 3600 + self.close.minute * 60

    def status(self, now: datetime | None = None) -> dict:
        """'open', 'pre', 'post' or 'closed', with the next open/close (ISO, exchange time)."""
        now = (now or self.now()).astimezone(self.tz)
        today = now.date()
        state, reason = "closed", None
        if self.is_trading_day(today):
            open_dt, close_dt = self.session_bounds(today)
            if open_dt <= now < close_dt:
                state = "open"
            elif self.pre_open and datetime.combine(today, self.pre_open, self.tz) <= now < open_dt:
                state = "pre"
            elif self.post_close and close_dt <= now < datetime.combine(today, self.post_close, self.tz):
                state = "post"
        else:
            reason = self._holiday_name(today) or "Weekend"
        if state == "open":
            next_close = self.session_bounds(today)[1]
            next_open = self.session_bounds(self.next_trading_day(today))[0]
        else:
            d = today if (self.is_trading_day(today) and now < self.session_bounds(today)[0]) else self.next_trading_day(today)
            next_open, next_close = self.session_bounds(d)
        labels = {"open": "Market open", "pre": "Pre-open", "post": "Closing session", "closed": "Market closed"}
        if self.code == "US":
            labels.update({"pre": "Pre-market", "post": "After hours"})
        return {"exchange": self.code, "state": state, "label": labels[state], "reason": reason,
                "now_local": now.isoformat(timespec="seconds"), "next_open": next_open.isoformat(),
                "next_close": next_close.isoformat()}


US_EXCHANGE = Exchange(
    "US", "NYSE / NASDAQ", NY, REGULAR_OPEN, REGULAR_CLOSE, PRE_OPEN, POST_CLOSE, is_trading_day,
    lambda d: holidays(d.year).get(d), early_close=lambda d: EARLY_CLOSE if d in early_closes(d.year) else None)
NSE_EXCHANGE = Exchange(
    "NSE", "National Stock Exchange of India", IST, NSE_OPEN, NSE_CLOSE, NSE_PRE_OPEN, NSE_POST_CLOSE,
    nse_is_trading_day, lambda d: NSE_HOLIDAYS.get(d))
# currencies trade around the clock on weekdays
FX_EXCHANGE = Exchange("FX", "Foreign exchange", IST, time(0, 0), time(23, 59), None, None,
                       lambda d: d.weekday() < 5, lambda d: None)
