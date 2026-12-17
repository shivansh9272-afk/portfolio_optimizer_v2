"""
cli.py
------
Command-line tools (same services as the web app):

    python -m backend.cli bootstrap [--profile standard]   universe + full history + demo portfolio + train
    python -m backend.cli update-data [--full]             download new daily bars
    python -m backend.cli train [--profile quick|standard|full]
    python -m backend.cli rescore                          refresh forecasts with the saved model
    python -m backend.cli update-funds [--full]            Indian mutual funds: AMFI NAVs + metrics
    python -m backend.cli status

Add --synthetic to any command to use the offline simulator's database.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time


def _wait(job, label: str) -> dict:
    """Block until a background job finishes, printing its progress."""
    last = ""
    while job.status in ("queued", "running"):
        line = f"\r[{label}] {job.progress * 100:5.1f}%  {job.message[:90]:<90}"
        if line != last:
            sys.stdout.write(line)
            sys.stdout.flush()
            last = line
        time.sleep(0.5)
    print(f"\r[{label}] {job.status.upper()}  {job.error or ''}".ljust(110))
    if job.status != "succeeded":
        raise SystemExit(1)
    return job.result or {}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m backend.cli")
    parser.add_argument("--synthetic", action="store_true")
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bootstrap")
    b.add_argument("--profile", default=None)
    b.add_argument("--no-train", action="store_true")
    u = sub.add_parser("update-data")
    u.add_argument("--full", action="store_true")
    t = sub.add_parser("train")
    t.add_argument("--profile", default=None)
    sub.add_parser("rescore")
    f = sub.add_parser("update-funds")
    f.add_argument("--full", action="store_true")
    sub.add_parser("status")
    args = parser.parse_args(argv)

    if args.synthetic:
        os.environ["WEALTHLY_DATA_MODE"] = "synthetic"
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    from .config import load_settings
    from .context import all_download_symbols, build_context
    from .services.seed import seed_demo

    ctx = build_context(load_settings())

    if args.cmd in ("bootstrap", "update-data"):
        if args.cmd == "bootstrap" and ctx.provider.name == "yahoo":
            with ctx.factory() as db:
                print("Refreshing S&P 500 / NASDAQ-100 members:", ctx.universe.refresh(db))
                print("Refreshing NIFTY 50 members:", ctx.universe.refresh_nifty(db))
        syms = all_download_symbols(ctx)
        job = ctx.jobs.submit("data", "data", lambda j: ctx.market.update_history(
            syms, full=getattr(args, "full", False), progress=lambda f, m: j.update(f, m)))
        print(json.dumps(_wait(job, f"prices x{len(syms)}"), default=str))
    if args.cmd == "update-funds":
        try:
            print(json.dumps(_wait(ctx.funds.start_refresh(full=args.full), "mutual funds"), default=str))
        finally:
            ctx.jobs.shutdown()
        return
    from .services.model_service import ModelUnavailable

    try:
        _run_model_commands(ctx, args, seed_demo)
    except ModelUnavailable as exc:
        raise SystemExit(str(exc)) from None
    finally:
        ctx.jobs.shutdown()


def _run_model_commands(ctx, args, seed_demo) -> None:
    if args.cmd == "bootstrap":
        if not ctx.prefs.get("demo_seeded"):
            with ctx.factory() as db:
                print("Demo portfolio:", seed_demo(db, ctx.portfolio, ctx.market))
            ctx.prefs.update({"demo_seeded": True})
        if not args.no_train:
            print(json.dumps(_wait(ctx.models.start_training(args.profile), "train LSTM"), default=str))
    elif args.cmd == "train":
        print(json.dumps(_wait(ctx.models.start_training(args.profile), "train LSTM"), default=str))
    elif args.cmd == "rescore":
        job = ctx.models.rescore()
        if job is None:
            raise SystemExit("No trained model yet - run: python -m backend.cli train")
        print(json.dumps(_wait(job, "rescore"), default=str))
    elif args.cmd == "status":
        with ctx.factory() as db:
            st = ctx.models.status(db)
        print(json.dumps({"coverage": ctx.market.coverage(), "model": st.get("latest", {}).get("metrics", {}).get("oos"),
                          "runs": st["runs"][:3], "torch_error": st.get("torch_error")}, indent=2, default=str))


if __name__ == "__main__":
    main()
