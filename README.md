# Wealthly — Portfolio Optimizer v2

A full-stack portfolio app for **S&P 500 and NASDAQ stocks**: live prices, a
portfolio ledger, a **PyTorch LSTM** trained on ~520 stocks since 2010,
Monte Carlo price projections, a constrained Markowitz optimizer and an
honest walk-forward backtest — plus **India**: live **NIFTY 50** tracking and
10-year performance in rupees (a $ / ₹ switch shows prices in either currency
at the live rate) and the **top Indian mutual funds** with 10 years of year-by-year
performance and a large vs mid vs small cap comparison. Twelve web pages talk
to a FastAPI backend over REST and a WebSocket; everything is stored in a
local SQLite database.

It is the successor of `portfolio_optimizer` (v1). v1 is left untouched; see
[What changed from v1](#what-changed-from-v1-and-why) for the problems that
were fixed.

> **Not investment advice.** Forecasts are statistical estimates with wide
> error bands. The LSTM's measured skill is shown in the app — read it before
> trusting any number.

---

## Contents

1. [Quick start](#quick-start)
2. [The pages](#the-pages)
3. [How it works](#how-it-works)
4. [Data and data modelling](#data-and-data-modelling)
5. [The LSTM model](#the-lstm-model)
6. [From model score to expected return](#from-model-score-to-expected-return)
7. [Risk models and projections](#risk-models-and-projections)
8. [Optimizer and backtest](#optimizer-and-backtest)
9. [India: NIFTY 50](#india-nifty-50)
10. [Mutual funds (India)](#mutual-funds-india)
11. [Real-time tracking](#real-time-tracking)
12. [What changed from v1 and why](#what-changed-from-v1-and-why)
13. [Configuration](#configuration)
14. [Command line](#command-line)
15. [API reference](#api-reference)
16. [Tests](#tests)
17. [Limitations](#limitations)
18. [Troubleshooting](#troubleshooting)

---

## Quick start

**Requirements:** Python 3.11 or newer (developed and tested with 3.14) and an
internet connection. About 1–2 GB of disk for the Python packages (mostly
PyTorch) and ~200 MB for the price database.

### Windows

Double-click **`start.bat`**. The first time it creates a virtual environment
in `.venv`, installs the requirements (PyTorch is the big download — allow a
few minutes) and then opens **http://localhost:8000** in your browser.
Later starts take a few seconds. Press `Ctrl+C` in the console window to stop.

Before starting, the app checks every package it needs and lists all problems
at once. If Windows reports *"An Application Control policy has blocked this
file"*, see [Windows blocked a file](#windows-blocked-a-file-smart-app-control).

Or by hand, in a terminal inside this folder:

```bat
py -3 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python run.py
```

### macOS / Linux

```bash
./start.sh            # or: python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt && python run.py
```

### What happens on the first start

The app is usable immediately; background jobs are shown in a banner at the
top of every page.

| Step | Time (typical) | What it does |
|---|---|---|
| Index members | seconds | Downloads the current S&P 500 and NASDAQ-100 member lists from Wikipedia (a bundled snapshot is used if that fails). |
| Price history | 2–10 min | Daily OHLCV, dividends and splits since 2010 for ~530 symbols (stocks + indices + ETFs). |
| Demo portfolio | seconds | A sample portfolio (deposits, buys, sells since Jan 2024) so every page has something to show. Remove it in *Settings → Your data*. |
| Quick LSTM | 1–5 min | A small model on the 150 most liquid stocks, so forecasts appear quickly. |
| Standard LSTM | 15–45 min | The full model on all stocks (runs in the background; the quick model is replaced when it finishes). |
| Mutual funds | 2–10 min | The AMFI scheme list, then up to 13 years of daily NAVs for ~1,000 equity, index and hybrid funds (direct plans). Runs alongside the price download; the Mutual Funds page shows its progress. |

After that the app keeps itself current: new daily bars are downloaded after
each close, the model is re-scored with fresh data, and retrained when it is
older than 30 days (configurable); each evening (after ~11 pm IST, when AMFI
has published the day's NAVs) the fund NAVs are updated with one download.

### Offline demo mode

```bash
python run.py --synthetic
```

Runs against a built-in **market simulator** instead of Yahoo Finance: the same
~520 symbols with realistic prices, dividends, splits, market hours and live
ticks, but no internet needed. The NIFTY 50 stocks and Indian indices are
simulated too (NSE hours, rupee prices; the NIFTY's path follows the real
index's calendar-year returns), and so are ~300 mutual funds from fictional
fund houses marked "(sim)", whose mid- and small-cap returns follow the real
Midcap 150 / Smallcap 250 year-by-year pattern. It uses its own database
(`data/wealthly_synthetic.db`), so simulated prices never mix with real ones.
Useful for trying the app, for development and for the test suite.

Other options: `--port 8080`, `--host 0.0.0.0` (reach it from other devices on
your network), `--no-browser`, `--data-dir D:\wealthly-data`.

---

## The pages

| Page | What you get |
|---|---|
| **Dashboard** `/` | Portfolio value (live), today's change, total and time-weighted return, performance vs S&P 500 (1D … ALL), sector allocation, insights (diversification score, risk level, concentration warnings, the model's favourite and least favourite holding), holdings with live prices, best/worst performers, the LSTM's top picks, recent transactions. |
| **Charts** `/charts.html?symbol=AAPL` | Live **candlestick charts** for any stock, ETF or index: 1-, 5-, 15-, 30-minute and hourly candles, daily, weekly and monthly candles, with ranges from one day to the whole history. Indicators: volume, 20/50/200 moving averages, Bollinger bands, RSI and MACD (each in its own panel). **Replay** rewinds the chart and plays the candles back one by one at the speed you choose (or step with ← / →, drag the slider), so you can watch how the price and the indicators developed. The **projection** overlay draws the stock page's Monte Carlo fan (median, 50% and 90% bands) after the last candle. The newest candle keeps forming from live quotes; hover any candle for its open/high/low/close, or open the table view. |
| **Markets** `/markets.html` | Index cards (S&P 500, NASDAQ Composite, NASDAQ-100, Dow, Russell 2000, VIX) with intraday charts; a live **heat map** of the S&P 500 or NASDAQ-100 by sector and market cap; market breadth; sector moves; top gainers / losers / most active; the full constituent table (search, sort, live updates, model rank). |
| **NIFTY 50** `/nifty.html` | India's benchmark index and its 50 stocks, in rupees and on the NSE's clock (09:15–15:30 IST): cards for the NIFTY 50, SENSEX, NIFTY Bank, NIFTY IT, India VIX and USD/INR with today's path. **Performance**: growth of ₹10,000 in the four indices (1Y, 3Y, 5Y, 10Y, Max), their returns over 1 week … 10 years (total, and % a year from 3 years on), the NIFTY 50 year by year for the last 10 years plus this year, and an at-a-glance panel (best and worst year, up years, deepest fall and its recovery, volatility, distance from the 52-week and all-time high). A live heat map coloured by today's change or the 1-month, YTD, 1-year or 3-year return; breadth; sector moves today or over 1W/1M/YTD/1Y; gainers / losers / most active by turnover; the constituents in two views — today (price, 1-year return, 52-week range, P/E, dividend yield, market cap in ₹ lakh crore) and performance (1W … 1Y, 3Y and 5Y a year, volatility, beta). Every stock opens the stock page and the candlestick chart. See [India: NIFTY 50](#india-nifty-50). |
| **Mutual Funds** `/funds.html` | Indian mutual funds (AMFI data), always in rupees. **Large vs mid vs small cap funds**: growth of ₹10,000 over 10 years, year-by-year returns, returns by period with the spread between funds, holding-period odds ("how often did a 1/3/5/7/10-year investor lose money?"), the deepest falls and a ₹10,000 monthly SIP — with plain-language takeaways and what each category is suited for. **How to read returns** (total vs annualised %, calendar years, XIRR). **Top 100 funds** ranked by 1/3/5/10-year return, Sharpe, alpha, lowest volatility or smallest fall, filtered by category or fund house, in three views: returns (with a 10-year mini chart), **year by year for 10 years**, and risk. A risk-vs-return map. See [Mutual funds](#mutual-funds-india). |
| **Fund** `/fund.html?code=…` | One fund's full record: growth of ₹10,000 vs its benchmark index and its category average (1Y … Max), 10 calendar years + YTD with its rank in the category each year, returns by period (total %, % a year, what ₹10,000 became, vs benchmark and category, rank and quartile), falls from the peak, rolling 3-year returns, holding-period table, risk (volatility, Sharpe, Sortino, beta, alpha, R², tracking error, up/down capture), a **SIP calculator** (any amount and period, XIRR, vs benchmark and category) and the category's best funds. |
| **Stock** `/stock.html?symbol=AAPL` | Live quote incl. pre/post-market, price and volume chart (1D … MAX), key statistics (returns, 52-week range, volatility, beta, RSI, moving averages), the **projection fan chart** (1M / 3M / 6M / 1Y) with the expected return broken down into its parts, model inputs, company profile, your position, buy / sell / watch / alert buttons. Indian stocks (`RELIANCE.NS`) are shown in rupees with NSE hours and a CAPM projection against the NIFTY 50. |
| **Portfolio** `/portfolio.html` | Holdings detail (cost basis, realized/unrealized P&L, dividends), allocation, realized and forward-looking risk (volatility, Sharpe, Sortino, max drawdown, beta, VaR/CVaR), **risk contributions** per holding, correlation matrix, Monte Carlo projection of the whole portfolio. |
| **Analytics** `/analytics.html` | The LSTM's out-of-sample accuracy (information coefficient by month, hit rate, comparison with simple baselines, per-fold results) with retrain / re-score buttons; the **optimizer** (choose a universe, constraints, efficient frontier, target weights, rebalance preview and one-click execution); the **walk-forward backtest** vs SPY, QQQ and equal weight. |
| **Transactions** `/transactions.html` | The ledger: buys, sells, deposits, withdrawals, dividends, fees. The price is pre-filled from the historical close of the trade date; every entry is validated (no selling more than you own, no negative cash). CSV export. |
| **Watchlist** `/watchlist.html` | Live quotes, 30-day sparklines, 52-week range, model rank, reordering, **price alerts** (checked on every live tick, optional browser notifications). |
| **Settings** `/settings.html` (⚙ in the header) | Light/dark theme and a colour-blind-safe palette, market assumptions (risk-free rate: live T-bill yield or fixed; equity risk premium), **India & mutual funds** (India risk-free rate and equity risk premium, direct or regular plans, which fund categories to track, automatic NAV updates, "Update fund NAVs now"), optimizer limits, live-data options, dividend accounting, model profile and retraining, data coverage and update buttons, export / import / reset. |

A search box in the header finds any symbol (local universe first, then Yahoo
search); a ticker tape shows the major indices live on every page (the Indian
ones on the NIFTY 50 and Mutual Funds pages, where the status pill shows the NSE).

**$ / ₹ switch.** Every page shows money in its market's currency — dollars for
the US pages and US stocks, rupees (₹, Indian digit grouping, lakh / crore) for
the NIFTY 50 page and Indian stocks. The **$ ₹** switch in the header shows the
amounts in the other currency instead, converted at the live USD/INR rate
(`INR=X`, refreshed with the quotes): prices, market caps, turnover, P&L, chart
axes and alerts. The choice is remembered separately for the US and the Indian
pages. Index levels (points) and percentages don't change, and history is
converted at today's rate, so returns stay those of the original currency. The
Transactions ledger is kept in dollars and the mutual fund pages in rupees, so
there the switch is shown but locked (hover it for the reason).

---

## How it works

```
 Browser: 9 HTML pages · vanilla JavaScript modules · Chart.js · Lightweight Charts
      │  REST  /api/*                        │  WebSocket  /ws/quotes
      ▼                                      ▼
 FastAPI app (backend/main.py) ─── also serves the frontend as static files
      ├── api/        HTTP + WebSocket routes (market, portfolio, analytics, system)
      ├── services/   market data store, live quote hub, ledger, portfolio analytics,
      │               optimizer/backtest service, model service, scheduler, background jobs
      ├── ml/         features, LSTM, training, expected returns, risk models,
      │               optimizer, backtest, Monte Carlo projection, metrics
      └── SQLite (data/wealthly.db) + model artifacts (data/models/run_NNNN/)
               ▲
 Yahoo Finance via yfinance: daily history · batch quotes · real-time WebSocket stream · search
 Wikipedia: current S&P 500 / NASDAQ-100 members
```

```
portfolio_optimizer_v2/
├── run.py                 start the app (python run.py [--synthetic])
├── start.bat / start.sh   one-click launchers (create .venv on first run)
├── requirements.txt
├── backend/
│   ├── main.py            FastAPI app, startup/shutdown
│   ├── _compat.py         start-up checks; fallbacks when Windows blocks compiled files
│   ├── config.py          settings (env vars) and default preferences
│   ├── context.py         wires all services together
│   ├── database.py        SQLite engine (WAL mode), sessions
│   ├── models.py          ORM tables
│   ├── schemas.py         request validation (Pydantic)
│   ├── cli.py             command-line tools
│   ├── api/               routes: market.py, portfolio.py, analytics.py, system.py, ws.py
│   ├── services/          providers.py (Yahoo + simulator), streaming.py, market_data.py,
│   │                      live.py, market_hours.py, universe.py, ledger.py, portfolio.py,
│   │                      analytics.py, model_service.py, scheduler.py, jobs.py, prefs.py, seed.py
│   └── ml/                features.py, lstm.py, training.py, evaluation.py,
│                          expected_returns.py, risk_models.py, optimization.py,
│                          projection.py, backtest.py, metrics.py
├── frontend/              index.html, markets.html, charts.html, stock.html, portfolio.html,
│                          analytics.html, transactions.html, watchlist.html, settings.html
│   └── assets/            css/app.css, js/core/*.js (API client, live client, UI, charts,
│                          candles.js = indicators + live candles), js/pages/*.js (one module
│                          per page), vendor/ (Chart.js, TradingView Lightweight Charts)
├── scripts/report.py      terminal report (successor of v1's main.py)
├── tests/                 103 automated tests (+ JavaScript tests in tests/js)
└── data/                  universe_snapshot.csv; database and models are created here
```

The important functions carry docstrings and comments that explain *why*
they work the way they do — start with `backend/ml/features.py`,
`backend/ml/training.py`, `backend/ml/expected_returns.py`,
`backend/services/ledger.py` and `backend/services/market_data.py`.

---

## Data and data modelling

### Sources

| Data | Source | Refresh |
|---|---|---|
| Index members, sector, industry | Wikipedia's S&P 500 and NASDAQ-100 tables (fallback: `data/universe_snapshot.csv`) | weekly |
| Daily OHLCV, dividends, splits since 2010 | Yahoo Finance (`yfinance.download`) | after every close, incrementally |
| Live quotes (price, change, volume, market cap, 52-week range, market state) | Yahoo batch quote endpoint | every 20 s while the market is open, every 5 min when closed |
| Real-time ticks | Yahoo streaming WebSocket | sub-second while stocks trade |
| Intraday charts (1D / 5D) | Yahoo 5-minute / 30-minute bars | cached for 1 minute |
| Company profile | Yahoo `Ticker.info` | cached for 6 hours |
| Risk-free rate | 13-week T-bill yield (`^IRX`) | daily |
| NIFTY 50 members, sector | Wikipedia's NIFTY 50 table (fallback: `data/nifty50_snapshot.csv`) | weekly |
| Indian prices and quotes | Yahoo Finance, NSE symbols (`RELIANCE.NS`), indices `^NSEI`, `^BSESN`, `^NSEBANK`, `^CNXIT`, `^INDIAVIX`, `INR=X` | like US symbols, on the NSE calendar |
| Mutual fund list and daily NAVs | [AMFI](https://www.amfiindia.com/net-asset-value) `NAVAll.txt` (every open-ended scheme) | each evening after ~11 pm IST |
| Mutual fund NAV history | [mfapi.in](https://www.mfapi.in/) (AMFI's historical NAVs as JSON) | once per fund; afterwards appended from the daily AMFI file |

### What is stored (SQLite, `data/wealthly.db`)

| Table | Contents |
|---|---|
| `securities` | symbol, name, sector, industry, asset class, index membership, market cap |
| `price_bars` | one row per symbol and trading day: split-adjusted open/high/low/close, volume, cash dividend, split ratio. Primary key (symbol, date), stored `WITHOUT ROWID` — about 2 million rows |
| `portfolios`, `transactions` | the ledger: BUY, SELL, DEPOSIT, WITHDRAWAL, DIVIDEND, FEE, with quantity and price *as traded* |
| `watchlist`, `price_alerts` | your lists and alert rules (with the time and price an alert fired) |
| `model_runs`, `forecasts` | every training run with its metrics, and the scores and expected returns it produced — versioned, so every forecast can be traced to the model that made it |
| `app_settings` | your preferences |
| `mf_schemes` | every AMFI scheme (code, name, fund house, category, plan, option, ISINs, latest NAV), whether it is tracked, and its computed metrics (JSON) |
| `mf_nav` | daily NAV history of the tracked funds since 2013: primary key (code, date), `WITHOUT ROWID` — about 3 million rows |

The fund comparison and category statistics are also cached in
`data/funds_summary.json`, so the Mutual Funds page answers instantly. A database from
an older version is upgraded automatically on start (new columns and tables are
added; nothing is re-downloaded).

### Modelling rules that keep the numbers right

- **Prices are stored split-adjusted, with dividends in their own column** —
  not Yahoo's "Adj Close". Total return is then exact:
  `r_t = (close_t + dividend_t) / close_{t-1} − 1`. (Adjusted closes are
  rewritten every time a new dividend is paid, which would silently change
  stored history.)
- **Splits.** After a split Yahoo rescales the whole price history, so an
  incremental update that sees a new split re-downloads that symbol in full.
  Trades are stored as you made them — e.g. 10 NVDA at $480 in January 2024 —
  and the ledger converts them to today's share basis with the split factors
  (100 shares at $48 after the 10-for-1 split), so cost basis and P&L are
  unaffected.
- **The ledger is the single source of truth.** Positions, cash, cost basis
  (average-cost method), realized P&L and dividends are *derived* by replaying
  the transactions, never stored separately, so they can't drift out of sync.
  Every new or deleted transaction is validated by replaying the whole ledger:
  no selling shares you don't own and no negative cash *at any point in time*,
  so a back-dated trade can't silently break a later one.
- **Dividends** are credited automatically on ex-dates for the shares held the
  evening before (can be switched off in Settings).
- **Returns are time-weighted.** Deposits and withdrawals are not performance:
  the daily return is `(V_t − flow_t) / V_{t−1} − 1`, compounded — the way
  brokers report performance, and directly comparable with the benchmark's
  total return.
- **Market calendar.** NYSE holidays (including Good Friday and observed
  dates), early closes and the pre/post-market sessions are computed by rule,
  so "today's change", staleness checks and projection dates use real trading
  days. Indian symbols follow the NSE's own calendar (published holiday lists
  for 2025–2026) and its 09:15–15:30 IST session.
- **No look-ahead in the model.** Features for day *t* use data up to *t*
  only. A test builds the features on data cut at a date and checks they are
  identical to the features built with the future included.

---

## The LSTM model

**One global model for the whole market.** v1 trained a separate small
network per stock on six years of data (~1,500 examples each). v2 trains a
single LSTM on the panel of all S&P 500 and NASDAQ-100 stocks since 2010 —
about 2 million stock-days — so patterns such as momentum, mean reversion and
volatility regimes are learned from ~100× more examples.

| | |
|---|---|
| **Input** | the last 40 trading days (standard profile) of 13 features per stock |
| **Features** | daily return, market return and intraday range (in units of the stock's own volatility); volume vs. its 63-day average; distance to the 20/50/200-day moving averages; RSI(14); MACD histogram; volatility regime (21-day vs. 63-day); 12-1 month momentum; distance below the 52-week high; 126-day beta. All scale-free, so no scaler has to be fitted (v1's scaler leaked test data) |
| **Target** | the stock's return over the next 21 trading days *relative to the average stock that day*, divided by its volatility. The model's job is ranking stocks; the market's direction comes from the CAPM prior |
| **Network** | LSTM(64) → dropout → LSTM(32) → dropout → Dense(16) → 1; Huber loss, AdamW, learning-rate schedule, gradient clipping |
| **Training** | walk-forward folds with a 21-day embargo (below); early stopping on the rank correlation of a 12-month validation block; the final model is trained on all labelled data and fine-tuned on the latest year |
| **Evaluation** | out-of-sample information coefficient (IC — the daily rank correlation between forecast and realized return), its t-statistic on non-overlapping periods, hit rate, top-minus-bottom decile spread and IC by month, compared with 12-1 momentum and the 200-day trend on exactly the same stock-days |

```
2010 ............................................................ today
|---------- train ----------|emb|-- val --|emb|-- test (fold 1) --|
|--------------- train ---------------|emb|-- val --|emb|-- test (fold 2) --|
|--------------------- train ---------------------|emb|-- val --|emb|-- test (fold 3) --|
```

Each fold trains only on data that ends before its test year, exactly as if
the model had been run back then. The test-year predictions are the
out-of-sample record used for every accuracy number and for the backtest.
The embargo drops the 21 days before each validation/test block from training,
because their targets would overlap it.

| Profile | Stocks | Lookback | Folds | Max epochs | Network | Typical time |
|---|---|---|---|---|---|---|
| `quick` | 150 most liquid | 30 days | 2 | 4 | 32/16 | 1–5 min |
| `standard` (default) | all ~520 | 40 days | 3 | 8 | 64/32 | 15–45 min |
| `full` | all ~520 | 60 days | 5 | 15 | 64/32, 3-seed ensemble | 1–3 h |

Choose the profile in *Settings → Forecasting model* and retrain from the
Analytics page. Times are CPU times on a 4–8-core laptop; no GPU is needed.

**What accuracy to expect.** Nobody predicts individual stock prices
precisely. For one-month stock rankings, an out-of-sample IC of 0.02–0.05 is
considered useful by professional quants. The Analytics page shows the
measured IC, its t-statistic and how it compares with the simple baselines —
and if the model shows no significant skill, its influence on expected returns
automatically drops to zero (next section).

---

## From model score to expected return

```
expected return  =  risk-free rate + beta × equity risk premium  +  alpha
                    \______________ CAPM prior _______________/     \_ LSTM view _/
```

1. **CAPM prior** — what a stock should earn with no view at all: the
   risk-free rate (live T-bill yield, or your setting) plus its beta
   (2 years of daily returns, Blume-adjusted towards 1) times the equity risk
   premium (5 % by default).
2. **Grinold's alpha** — `alpha = IC × residual volatility × z-score`, where
   *z* is how far the stock's LSTM score is above the average stock today and
   *IC* is the model's *measured* out-of-sample skill. The IC is used in full
   only when its t-statistic is at least 2, scaled down below that, and set to
   zero when it is not positive. A model without skill therefore contributes
   nothing.
3. **Signal decay.** The LSTM forecasts one month ahead, and its rankings
   change from month to month. The app measures how much a stock's rank
   persists after 21 trading days (ρ) and uses it:
   - **"Expected 1-year return"** (stock page, holdings, watchlist,
     projections) = prior + one month of alpha plus a fading tail,
     `alpha × (1 + ρ + ρ² + … + ρ¹¹)`.
   - **"Exp. return (ann.)"** in the optimizer = prior + `alpha × 12`, the rate
     earned by a portfolio that is re-forecast and rebalanced every month —
     which is how the optimizer and backtest use it.

The stock page shows this breakdown for every stock.

---

## Risk models and projections

- **Covariance:** Ledoit–Wolf shrinkage of one year of daily total returns
  towards a constant-correlation target. The sample covariance of hundreds of
  stocks is too noisy — optimizers "error-maximize" on it.
- **Volatility:** GARCH(1,1) per stock, fitted by maximum likelihood with
  variance targeting (falls back to EWMA when a fit is unstable). Today's
  volatility decays towards its long-run level, so a projection made in a
  turbulent week starts wide and then narrows.
- **Monte Carlo projection (stock page):** 5,000 simulated paths with
  Student-t(5) shocks (fat tails), GARCH volatility evolving per path, the
  expected-return drift with a fading LSTM alpha, and the Itô correction so
  the average path grows at the expected return. The fan chart shows the
  5/25/50/75/95th percentiles; the tiles show the expected and median price,
  the probability of a gain and of a 10 % loss, and the 95 % VaR and expected
  shortfall at the horizon.
- **Portfolio projection:** all holdings simulated jointly (Cholesky factor of
  the shrunk covariance with a common multivariate-t shock), so both
  diversification and crash correlation are represented.
- **Portfolio risk page:** realized volatility, Sharpe, Sortino, max drawdown,
  beta and historical VaR/expected shortfall from your time-weighted history;
  forward-looking volatility, beta, 1-day VaR and each holding's **share of
  total risk** (a 10 % position can carry 20 % of the risk).

---

## Optimizer and backtest

**Optimizer** (Analytics page). Pick a universe — your holdings, holdings +
watchlist, the LSTM's top picks from the S&P 500 or NASDAQ-100, or any list of
tickers — and the app solves a long-only mean-variance problem with the
expected returns above, the Ledoit–Wolf covariance, a **maximum weight per
stock** (20 % by default) and a **maximum weight per sector** (40 %). It shows
the efficient frontier (from the minimum-volatility portfolio to the
highest-return one), the max-Sharpe and min-volatility portfolios, where your
current portfolio and an equal-weight portfolio sit, and the target weights.
**Rebalance** turns target weights into whole-share trades (sells first, a
cash reserve you choose), previews them, and records them in the ledger.

**Walk-forward backtest.** On the last trading day of every month it uses only
data available then (prices for risk, *out-of-sample* LSTM scores for alpha),
picks the top-N stocks, solves the same constrained optimization, pays
transaction costs (10 bps per trade by default) on the turnover, and holds the
drifting weights until the next month-end. A stock already held is kept while
it still ranks in the top 2×N, which avoids needless trading. Strategies
compared: *ML optimized*, *ML top-N equal weight* (isolates stock selection),
*equal weight of the whole universe*, and buy-and-hold SPY and QQQ. The
backtest covers the model's out-of-sample period (the last 3 years with the
standard profile, 5 with the full one).

---

## India: NIFTY 50

The NIFTY 50 page tracks India's benchmark index and its 50 stocks next to the
US markets.

- **Symbols.** NSE stocks use Yahoo's `.NS` suffix (`RELIANCE.NS`, `TCS.NS`,
  `M&M.NS`); indices are `^NSEI` (NIFTY 50), `^BSESN` (SENSEX), `^NSEBANK`,
  `^CNXIT` and `^INDIAVIX`; `INR=X` is the dollar in rupees. The member list is
  refreshed weekly from Wikipedia, with a bundled snapshot as fallback; members
  that left the index are flagged out, new ones are added.
- **Prices in rupees, Indian formats.** ₹12,34,567.89 grouping; market caps in
  lakh crore (1 L Cr = ₹1,00,000 crore = ₹10¹²). The header's $ / ₹ switch
  shows them in dollars at the live USD/INR rate instead.
- **Performance** (`/api/market/performance?index=nifty50`, computed from the
  stored daily bars). Index returns are *price* returns, as the indices are
  published (the NIFTY 50's dividends add roughly 1–1.5% a year); stock returns
  are *total* returns (price + dividends). Periods of a year or more are also
  shown "a year" (annualised): +214% over 10 years is 12.1% a year, because
  1.121¹⁰ ≈ 3.14. Calendar years run from the last close of the previous year;
  the current year is shown as YTD and isn't counted as a best or worst year.
  The deepest fall is the largest peak-to-trough drop in the last 10 years, with
  how long the index took to get back to the old high. A sector's return is the
  equal-weighted average of its stocks in the index. The same endpoint works for
  `sp500` and `ndx100`.
- **NSE calendar and session.** Status (pre-open 09:00, open 09:15–15:30,
  closing session to 16:00 IST, holidays), intraday candles and the live candle
  all follow the NSE, so a chart's axis reads 09:15–15:30 India time for every
  viewer. Projection dates are NSE trading days.
- **Projections.** The LSTM was trained on US stocks, so Indian stocks get the
  CAPM drift: India risk-free rate + beta (measured against the NIFTY 50) ×
  India equity risk premium (6% and 7% by default, editable in Settings), with
  the same GARCH volatility and fat-tailed Monte Carlo simulation as US stocks.
- **Tracked, not traded.** The portfolio ledger is kept in US dollars, so
  Indian stocks can be watched, charted, projected and alerted on, but buying
  them in the portfolio is refused (rupee prices would otherwise be counted as
  dollars).

---

## Mutual funds (India)

### Data pipeline

1. **Scheme list and today's NAVs** — AMFI's `NAVAll.txt`, one file with every
   open-ended scheme (~14,000 plans), grouped by SEBI category
   ("Equity Scheme - Large Cap Fund") and fund house.
2. **Which funds are tracked** — the growth option of direct plans (or regular
   plans, Settings) in the equity, index, international, hybrid and solution
   categories (Settings can drop hybrids or add debt funds), that reported a NAV
   in the last month: about a thousand funds.
3. **NAV history** — from mfapi.in for each tracked fund since 1 January 2013
   (when direct plans started), downloaded once with four parallel requests and
   retries. After that, each day's NAV is appended from the AMFI file, so the
   daily update is a single small download; a fund that missed more than ten
   days is re-downloaded in full.
4. **Cleaning** — a NAV that jumps more than 20% in a day and comes back (a
   typing error) is dropped; a permanent jump (a change of face value) rescales
   the earlier history, so returns stay continuous.
5. **Metrics** for every fund, category ranks, quartiles and medians, the
   benchmark statistics and the large/mid/small comparison — stored, so the
   pages load instantly.

### What the numbers mean

| Measure | Definition |
|---|---|
| Total (absolute) return | NAV(end) / NAV(start) − 1, using the last NAV on or before the start date. ₹10,000 became ₹10,000 × (1 + total). Periods under a year (1M, 3M, 6M, YTD) are shown only this way. |
| Annualised return (CAGR, "% a year") | (1 + total)^(1/years) − 1 — the steady yearly rate with the same end result. +159% over 10 years = 10% a year (1.10¹⁰ = 2.59). |
| Calendar-year return | Last NAV of the year / last NAV of the previous year − 1; the 10 most recent full years plus this year to date. A fund that didn't exist for the whole year shows "—". |
| Rolling / holding-period returns | The CAGR of every N-year period starting at a month end (N = 1, 3, 5, 7, 10): worst, median, best, how often it was negative and how often it beat 7% a year (a typical bank FD). |
| Volatility, Sharpe, Sortino | From daily NAV changes over the last 3 years: annualised standard deviation; (annualised mean return − India risk-free rate) / volatility; the same over downside volatility only. |
| Beta, alpha, R², tracking error, information ratio, up/down capture | Against the category's benchmark over 3 years (Jensen's alpha, annualised; capture ratios from monthly returns). |
| Maximum drawdown | The deepest fall from a previous peak, with the peak, bottom and recovery dates. |
| SIP return (XIRR) | A fixed amount on the first NAV day on or after the same date each month; XIRR is the annual rate that turns the dated instalments into the final value. |
| Rank / quartile | Position among the tracked funds of the same SEBI category for that period (Q1 = top quarter). |

**Benchmarks.** AMFI doesn't publish index values, so each benchmark is the
longest-running *index fund* that tracks it — NIFTY 50 for large caps, NIFTY
Midcap 150 for mid caps, NIFTY Smallcap 250 for small caps, NIFTY LargeMidcap
250 for large & mid caps, NIFTY 500 for other equity funds (falling back to a
broader index when a fund doesn't exist). That is a total-return series after a
small index-fund fee — a fairer yardstick than the price index, which ignores
dividends. The fund page names the index fund used.

**Category average vs typical fund.** The *category average* is an
equal-weighted portfolio of all the category's funds, rebalanced daily; it
drives the headline numbers, the growth chart, the year-by-year returns, the
falls, holding periods and SIP of the comparison. The *typical fund* is the
median fund, shown with the range from the worst to the best fund.

### Large vs mid vs small cap — how to use it

The comparison shows what history says: long-run returns, how deep the falls
were, how long they took to recover and how the odds of a loss shrink with the
holding period. It deliberately does not pick a winner for you: which mix suits
you depends on your goal, time horizon and how large a temporary fall you can
sit through without selling. The page describes what each category is (SEBI
definitions) and the horizons each is commonly used for. **Past performance
does not guarantee future returns; this is educational information, not
investment advice.** For advice on your situation, consult a SEBI-registered
investment adviser.

Caveats: only funds that exist today are included (survivorship bias makes
history look a little better than it was); returns are after fund expenses but
before tax and exit loads; direct plans exist only since 2013, so "since
launch" starts there.

---

## Real-time tracking

- **Streaming:** the backend holds one WebSocket connection to Yahoo's
  streaming service (the feed behind live prices on finance.yahoo.com),
  subscribed to the indices, benchmark ETFs, every S&P 500 / NASDAQ-100
  member and anything in your portfolio, watchlist or alerts. It reconnects
  automatically with back-off.
- **Polling:** batch quotes every 20 s while the market is open (5 min when
  closed) fill in fields the stream doesn't carry and keep prices current if
  the stream drops. Both intervals are configurable; streaming can be turned
  off.
- **To the browser:** each page opens `/ws/quotes`, subscribes to the symbols
  it shows, and receives changed quotes once per second — prices flash on
  change and portfolio values are recomputed live. If the WebSocket is
  blocked, pages fall back to polling `/api/quotes`.
- **Market state:** the status pill in the header shows whether the market is
  open, in pre/post-market or closed; extended-hours prices are shown
  separately on the stock page.
- **Alerts** are evaluated on every price update on the server, so they fire
  even when no page is open. They fire once and are marked as triggered;
  enable browser notifications on the Watchlist page to get a pop-up.

Yahoo's data is free and unofficial: most US quotes are real-time, but some
fields may be delayed, and Yahoo can rate-limit heavy use. The app backs off
automatically when that happens.

---

## What changed from v1 and why

| v1 | Effect | v2 |
|---|---|---|
| TensorFlow LSTM — but TensorFlow has no build for Python 3.14, so the import failed and the code silently fell back to historical average returns | The "LSTM forecasts" were really trailing averages (NVDA: +75 % a year) | PyTorch LSTM that trains on Python 3.14; model status and accuracy are shown in the app, and failures are reported instead of hidden |
| `MinMaxScaler` fitted on the whole price series, test period included | Information from the test period leaked into training | Scale-free features computed from past data only; tested for look-ahead and for leakage between stocks |
| A 1-day forecast multiplied by 252 | Daily noise inflated into huge annual returns | 21-day target, scaled by measured skill (Grinold), with measured signal decay |
| Weights optimized on 2019–2024 and backtested on the same 2019–2024 | Look-ahead bias ($250k → $6M) | Monthly walk-forward backtest with out-of-sample scores and trading costs |
| Sample covariance | Noisy, unstable weights | Ledoit–Wolf shrinkage; GARCH for volatility forecasts |
| Frontier swept target returns below the minimum-variance point | A "hook" that included inefficient portfolios | Frontier from minimum volatility up to maximum return |
| No position or sector limits | 64 % in NVDA | Max weight per stock and per sector (configurable) |
| 5 stocks, 6 years, results frozen in a JSON file, one static page | — | ~520 S&P 500 + NASDAQ-100 stocks since 2010, live prices, a database, twelve connected pages including live candlestick charts, the NIFTY 50 and Indian mutual funds |

The v1 entry point `main.py` is replaced by the web app and, for a terminal
summary, `scripts/report.py`.

---

## Configuration

Most options are on the **Settings** page and stored in the database:
market assumptions (risk-free rate mode, equity risk premium), India &
mutual funds (`india_risk_free_rate`, `india_equity_risk_premium`, `mf_plan`
direct/regular, `mf_universe` equity / equity_hybrid / all, `mf_auto_update`),
optimizer limits
(max weight, sector cap, top-N universe size, transaction costs), live data
(streaming on/off, polling intervals), accounting (automatic dividends,
benchmark), and the model (profile, automatic data updates, retrain interval,
number of Monte Carlo paths). *Export* downloads your transactions, watchlist,
alerts and settings as JSON; *Import* restores them (validated before anything
is replaced).

Start-up options are environment variables (or `run.py` flags):

| Variable | Default | Meaning |
|---|---|---|
| `WEALTHLY_DATA_MODE` | `live` | `live` (Yahoo) or `synthetic` (simulator); `--synthetic` |
| `WEALTHLY_HOST` | `127.0.0.1` | bind address; `--host` |
| `WEALTHLY_PORT` | `8000` | port; `--port` |
| `WEALTHLY_DATA_DIR` | `./data` | database and model folder; `--data-dir` |
| `WEALTHLY_HISTORY_START` | `2010-01-01` | first date of the price history |
| `WEALTHLY_BACKGROUND` | `1` | `0` disables live quotes and background jobs |
| `WEALTHLY_SCHEDULER` | `1` | `0` disables automatic data updates and training |
| `WEALTHLY_LOG_LEVEL` | `INFO` | logging level |

---

## Command line

The web app does everything automatically, but the same services are
available from a terminal (add `--synthetic` to use the simulator's database):

```bash
python -m backend.cli bootstrap              # members + full history + demo portfolio + train
python -m backend.cli update-data [--full]   # download new daily bars
python -m backend.cli train --profile full   # quick | standard | full
python -m backend.cli rescore                # refresh forecasts with the saved model
python -m backend.cli update-funds [--full]  # Indian mutual funds: AMFI NAVs + metrics
python -m backend.cli status

# terminal report: model accuracy vs baselines, top picks, an optimized portfolio, a backtest
python scripts/report.py
python scripts/report.py --tickers AAPL MSFT GOOGL AMZN NVDA
```

---

## API reference

Interactive documentation: **http://localhost:8000/api/docs**.

| Area | Endpoints |
|---|---|
| Candles | `GET /api/candles/{symbol}?interval=1m\|5m\|15m\|30m\|1h\|1d\|1wk\|1mo&range=1D…MAX` — OHLCV candles plus warm-up bars for the indicators (`visible_from` marks where the requested range starts) and the live quote |
| Market | `GET /api/market/overview`, `/api/market/indices?region=us\|in`, `/api/market/constituents?index=sp500\|ndx100\|nifty50`, `/api/market/performance?index=nifty50\|sp500\|ndx100` (index returns 1W … 10Y and by calendar year, stock and sector returns), `/api/market/heatmap`, `/api/market/movers`, `/api/market/sectors`, `/api/quotes?symbols=`, `/api/history/{symbol}?range=1D…MAX`, `/api/search?q=`, `/api/security/{symbol}` |
| Mutual funds | `GET /api/funds/status`, `/api/funds/top?sort=cagr_1y\|cagr_3y\|cagr_5y\|cagr_10y\|ret_6m\|ret_ytd\|sharpe\|sortino\|alpha\|max_dd\|volatility&group=&sub=&house=&q=&limit=100`, `/api/funds/categories`, `/api/funds/houses`, `/api/funds/compare`, `/api/funds/{code}`, `/api/funds/{code}/sip?amount=&years=`; `POST /api/funds/refresh` |
| Portfolio | `GET /api/portfolio/summary`, `/holdings`, `/history?range=`, `/allocation`, `/risk`, `/insights`, `/projection?days=`; `POST /api/portfolio/rebalance/preview`, `/rebalance/execute` |
| Ledger | `GET/POST /api/transactions`, `DELETE /api/transactions/{id}`, `GET /api/transactions/export.csv`, `GET /api/price-on?symbol=&date=` |
| Watchlist & alerts | `GET/POST /api/watchlist`, `DELETE /api/watchlist/{symbol}`, `PUT /api/watchlist/order`, `GET/POST /api/alerts`, `DELETE /api/alerts/{id}` |
| Model & analytics | `GET /api/model/status`, `POST /api/model/train`, `POST /api/model/rescore`, `GET /api/forecast/top`, `GET /api/forecast/{symbol}?horizon=1M\|3M\|6M\|1Y`, `GET /api/forecasts`, `GET /api/analytics/universes`, `POST /api/analytics/optimize`, `/backtest`, `/correlation` |
| System | `GET /api/status`, `GET/PUT /api/settings`, `POST /api/settings/reset`, `GET /api/jobs`, `POST /api/jobs/{id}/cancel`, `POST /api/data/update`, `POST /api/data/universe`, `GET /api/data/coverage`, `POST /api/demo/reset`, `POST /api/portfolio/clear`, `GET /api/export`, `POST /api/import` |
| Live | `WS /ws/quotes` — send `{"action": "subscribe", "symbols": [...]}`; receive `quotes`, `status` and `alert` messages |

---

## Tests

```bash
pip install -r requirements.txt
python -m pytest            # 100+ tests, a few minutes, no internet needed
```

They cover the market calendar, the ledger (splits, dividends, validation),
feature leakage, the quant maths (Ledoit–Wolf, GARCH parameter recovery,
optimizer constraints, betas, projections, IC, backtest costs), the LSTM
(learns a planted signal; save/load), the Yahoo integration (real yfinance
parsing code fed with recorded-style responses; the stream's protobuf
decoder; the Wikipedia parser), the whole API end-to-end, including the
WebSocket and alerts, against the simulator, the candlestick data (grouping into
weeks and months, intraday sessions, the live candle), and the fallbacks for PCs
where Windows blocks compiled files (simulated by failing those imports on
purpose), India (the NSE calendar and session, symbol regions, the NIFTY 50 parser, the
database upgrade, rupee candles, the performance endpoint against the NIFTY's real
calendar-year returns, refusing Indian trades in the USD ledger) and the mutual
funds (AMFI and mfapi.in parsers, the category classifier, every return and risk formula
against hand-computed numbers — CAGR, calendar years, drawdowns, beta, XIRR/SIP — and the
whole fund pipeline and API). With Node.js installed, run the JavaScript tests of the chart
maths (indicators, live candles, NSE sessions): `node --test tests/js/candles.test.mjs`.

---

## Limitations

- **Survivorship bias.** The universe is *today's* index members. Companies
  that were dropped or went bankrupt since 2010 are missing, which flatters
  every historical number, including the backtest of the equal-weight
  baseline.
- **Unofficial data.** Yahoo Finance has no official API; endpoints can change
  and heavy use gets rate-limited. The data layer isolates this in
  `backend/services/providers.py`, so another provider can be plugged in.
- **Model skill is small and varies over time.** Treat the LSTM as one input,
  check its out-of-sample record on the Analytics page, and remember that past
  accuracy does not guarantee future accuracy.
- **Simplified trading.** No taxes, no short selling, no margin; costs are a
  flat number of basis points; fractional shares are allowed in the ledger,
  rebalancing uses whole shares.
- **Single user, local.** There is no login. Don't expose the app to the
  internet (`--host 0.0.0.0` is meant for your home network).
- **India.** Indian stocks get CAPM projections (no LSTM), can't be held in the
  USD portfolio, and Yahoo's Indian quotes may lag the exchange depending on
  Yahoo's data feed.
- **Mutual funds.** AMFI's files don't include expense ratios or fund sizes
  (AUM), so they aren't shown; benchmarks are index funds (after their small
  fee) and some (e.g. NIFTY Midcap 150) only exist since 2019; today's funds
  only (survivorship bias); returns before tax and exit loads. mfapi.in is a
  free community service — if it is down, the first download waits and the
  page says so.

This software is for education and research. It is not investment advice.

The Charts page uses [TradingView Lightweight Charts™](https://www.tradingview.com/lightweight-charts/)
(Apache License 2.0, © TradingView, Inc.; see `frontend/assets/vendor/lightweight-charts.*.txt`);
the other charts use Chart.js (MIT).

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `pip install` fails on torch | Check `python --version` (3.11+, 64-bit). On Windows, install Python from python.org and tick "Add to PATH". |
| "Address already in use" | Another program uses port 8000: `python run.py --port 8080`. |
| "quotes delayed" in the status pill | Quotes couldn't be refreshed — no internet, or Yahoo is rate-limiting. The app retries with increasing pauses and recovers by itself; hover the pill for the error. Raise the polling interval in Settings if it keeps happening. |
| No forecasts yet | Training runs after the first download; progress is shown in the banner and on the Analytics page. |
| Mutual Funds page stays on "Preparing mutual fund data" | The first fund download needs amfiindia.com and api.mfapi.in. Check the internet connection (or a firewall/VPN blocking them) and press **Update NAVs**; the error is shown on the page. `python -m backend.cli update-funds` shows the progress in a terminal. |
| Fund NAVs are a day old | AMFI publishes each day's NAVs in the evening (by ~11 pm IST); the app checks every few hours after that. |
| Start again from scratch | Stop the app and delete `data/wealthly.db*`, `data/funds_summary.json` and `data/models/`. |
| Work without internet | `python run.py --synthetic` |
| "DLL load failed … An Application Control policy has blocked this file" | See the next section. |
| "DLL load failed … The specified module could not be found" | Install the latest [Microsoft Visual C++ Redistributable (x64)](https://aka.ms/vs/17/release/vc_redist.x64.exe), restart, try again. |

### Windows blocked a file (Smart App Control)

Windows 11's **Smart App Control** — or an Application Control policy on a work
or school PC — refuses to load some of the unsigned compiled files (`.pyd`,
`.dll`) that pip installs. Which files it blocks depends on their reputation,
so it differs from PC to PC, and reinstalling doesn't help. The app works
around what it can:

- **SQLAlchemy** (database): switches to its built-in pure-Python version
  automatically. Nothing to do; it is only slightly slower.
- **PyTorch** (LSTM): the app starts without the LSTM. Forecasts then use the
  CAPM prior only, and the Analytics page explains why.
- **numpy, pandas, scipy, pydantic**: there is no substitute. The start-up
  check names exactly which package was blocked.

If one of those is blocked, or you want the LSTM, pick one of these
(least disruptive first):

1. **Try Python 3.13 instead of 3.14.** Smart App Control judges unsigned files
   by how widely they are used, and the 3.13 builds of these packages are far
   more common, so fewer may be blocked (not guaranteed). Install Python 3.13
   from python.org, delete the `.venv` folder, run `py -3.13 -m venv .venv` in
   this folder, then `start.bat` as usual.
2. **Run the app in WSL** (Linux inside Windows), where the policy doesn't
   apply. In PowerShell as administrator run `wsl --install` and restart; then
   in the Ubuntu terminal:
   ```bash
   sudo apt update && sudo apt install -y python3-venv
   cp -r /mnt/c/Users/<your-user>/Desktop/Mk1/portfolio_optimizer_v2 ~/
   cd ~/portfolio_optimizer_v2 && rm -rf .venv      # the Windows venv can't be used here
   bash start.sh --no-browser
   ```
   and open http://localhost:8000 in your Windows browser (if it doesn't
   load, start with `bash start.sh --no-browser --host 0.0.0.0`).
3. **Turn off Smart App Control:** *Windows Security → App & browser control →
   Smart App Control settings → Off*. On many Windows 11 versions it can't be
   turned back on afterwards without resetting Windows, so decide deliberately.
4. **On a work or school PC,** ask IT to allow the Python packages.
