"""
report.py
---------
Terminal report - the successor of the original `main.py`.

Prints the data coverage, the LSTM's out-of-sample accuracy against simple
baselines, today's top model picks, an optimized portfolio for a list of
tickers and a walk-forward backtest, using the same services as the web app.

    python scripts/report.py                      # real data (after the app has downloaded it)
    python scripts/report.py --synthetic
    python scripts/report.py --tickers AAPL MSFT GOOGL AMZN NVDA
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def pct(x, d=1):
    return "   n/a" if x is None else f"{x * 100:6.{d}f}%"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--tickers", nargs="+", default=["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA"])
    args = ap.parse_args()
    if args.synthetic:
        os.environ["WEALTHLY_DATA_MODE"] = "synthetic"
    os.environ["WEALTHLY_BACKGROUND"] = "0"

    from backend.config import load_settings
    from backend.context import build_context

    ctx = build_context(load_settings())
    cov = ctx.market.coverage()
    print(f"\nData: {cov['symbols']} symbols, {cov['rows']:,} daily bars, {cov['first_date']} -> {cov['last_date']}")
    if not cov["rows"]:
        sys.exit("No price history yet - start the app once (python run.py) or run: python -m backend.cli update-data")

    with ctx.factory() as db:
        st = ctx.models.status(db)
        latest = st.get("latest")
        if latest:
            m = latest["metrics"]
            print(f"\nLSTM run #{latest['id']} ({latest['profile']}), {m['n_symbols']} stocks, data to {m['data_end']}")
            print(f"{'signal':<24}{'IC':>8}{'t-stat':>8}{'hit rate':>10}{'top-bottom decile':>20}")
            rows = [("LSTM (walk-forward)", m["oos"])] + [(k, v) for k, v in m.get("baselines", {}).items()]
            for name, r in rows:
                print(f"{name:<24}{r['ic_mean']:>8.3f}{(r['ic_tstat'] or 0):>8.1f}{pct(r['hit_rate']):>10}{pct(r['long_short_ann']):>20}")
            picks = ctx.models.top_picks(db, "all", 10)
            print("\nTop 10 model picks (expected annual return = CAPM prior + LSTM alpha):")
            for p in picks["top"]:
                print(f"  {p['symbol']:<6} {str(p['name'])[:30]:<30} mu {pct(p['mu'])}  alpha {pct(p['alpha_ann'])}  beta {p['beta']:.2f}")
        else:
            print("\nNo trained LSTM yet (python -m backend.cli train) - expected returns use the CAPM prior only.")

        res = ctx.analytics.optimize(db, "custom", args.tickers)
        print(f"\nMax-Sharpe portfolio for {', '.join(args.tickers)}  (Ledoit-Wolf shrinkage {pct(res['shrinkage'], 0)}):")
        for s, w in sorted(res["weights"].items(), key=lambda kv: -kv[1]):
            print(f"  {s:<6} {pct(w)}")
        print(f"  expected return {pct(res['expected_return'])}, volatility {pct(res['volatility'])}, Sharpe {res['sharpe']:.2f}")
        for note in res.get("notes", []):
            print("  note:", note)

        bt = ctx.analytics.backtest(db, "custom", args.tickers)
        print(f"\nWalk-forward backtest {bt['start']} -> {bt['end']} ({bt['n_rebalances']} monthly rebalances, costs included):")
        print(f"{'strategy':<20}{'CAGR':>8}{'vol':>8}{'Sharpe':>8}{'max DD':>9}")
        for name, mm in bt["metrics"].items():
            print(f"{name:<20}{pct(mm['cagr'])}{pct(mm['volatility'])}{(mm['sharpe'] or 0):>8.2f}{pct(mm['max_drawdown'])}")
    ctx.jobs.shutdown()


if __name__ == "__main__":
    main()
