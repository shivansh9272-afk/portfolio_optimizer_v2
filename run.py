"""
run.py
------
Start Wealthly (backend API + frontend) with one command:

    python run.py                  live Yahoo Finance data  ->  http://127.0.0.1:8000
    python run.py --synthetic      offline simulated market (no internet needed)
    python run.py --port 8080 --no-browser

The first live start downloads ~16 years of daily prices for ~530 symbols
(a few minutes) and then trains the LSTM in the background; progress is
shown in the app. See README.md for details.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import threading
import webbrowser


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Wealthly portfolio app")
    parser.add_argument("--synthetic", action="store_true", help="use the offline market simulator")
    parser.add_argument("--host", default=None, help="bind address (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=None, help="port (default 8000)")
    parser.add_argument("--data-dir", default=None, help="where the database and models are stored")
    parser.add_argument("--no-browser", action="store_true", help="don't open a browser tab")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    if args.synthetic:
        os.environ["WEALTHLY_DATA_MODE"] = "synthetic"
    if args.host:
        os.environ["WEALTHLY_HOST"] = args.host
    if args.port:
        os.environ["WEALTHLY_PORT"] = str(args.port)
    if args.data_dir:
        os.environ["WEALTHLY_DATA_DIR"] = args.data_dir

    logging.basicConfig(level=args.log_level.upper(),
                        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s", datefmt="%H:%M:%S")
    for noisy in ("yfinance", "peewee", "urllib3", "websockets", "httpx"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    # Check every dependency first and report all problems at once. On Windows,
    # Smart App Control can block compiled files that pip installed: SQLAlchemy
    # then switches to its pure-Python modules, and without PyTorch the app runs
    # with CAPM-only forecasts (no LSTM). Anything else blocked is explained here.
    from backend._compat import check_dependencies, format_report, sqlalchemy_mode

    problems = check_dependencies(live=os.environ.get("WEALTHLY_DATA_MODE", "live") != "synthetic")
    if problems:
        print("\n  Start-up check found problems:\n" + format_report(problems) + "\n")
    if any(p.required for p in problems):
        sys.exit("  Wealthly can't start until the ERROR lines above are fixed.")
    if sqlalchemy_mode() == "pure-python":
        print("  Note: Windows blocked SQLAlchemy's compiled speed-ups, so its pure-Python\n"
              "  version is used instead (works the same, nothing to do).\n")

    import uvicorn

    from backend.config import load_settings
    from backend.main import create_app

    settings = load_settings()
    app = create_app(settings)
    url = f"http://{'localhost' if settings.host in ('127.0.0.1', '0.0.0.0') else settings.host}:{settings.port}"
    print(f"\n  Wealthly is starting ({settings.data_mode} data)  ->  {url}\n")
    if not args.no_browser:
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host=settings.host, port=settings.port, log_level="warning")


if __name__ == "__main__":
    main()
