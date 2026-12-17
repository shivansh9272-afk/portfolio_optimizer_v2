"""
_compat.py
----------
Start-up robustness on locked-down Windows PCs.

Windows 11 "Smart App Control" and company "Application Control" (WDAC)
policies can refuse to load unsigned compiled files (.pyd / .dll) that pip
installed, for example

    ImportError: DLL load failed while importing _processors_cy:
                 An Application Control policy has blocked this file.

Reinstalling does not help: the same file is blocked again. This module

* lets SQLAlchemy fall back to its pure-Python code when Windows blocks its
  optional compiled speed-ups (``ensure_sqlalchemy``);
* treats PyTorch as optional: if it can't be loaded, the app runs without
  the LSTM and says why (``torch_status``);
* checks every compiled dependency once at start-up and explains which
  package is blocked and what to do about it (``check_dependencies``).
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.util
import logging
import os
import sys
from dataclasses import dataclass

log = logging.getLogger(__name__)

POLICY_HELP = """\
Windows refused to load files that pip installed. This is Windows 11 "Smart App
Control" (or an Application Control policy set by your organisation) blocking
unsigned files - reinstalling won't help. Options, explained step by step in
README.md > Troubleshooting > "Windows blocked a file":
  1. Use Python 3.13 instead of 3.14 (more widely used files, often not blocked).
  2. Run Wealthly inside WSL (Linux on Windows), where the policy doesn't apply.
  3. Turn off Smart App Control: Windows Security > App & browser control >
     Smart App Control settings > Off. On many Windows 11 versions it can't be
     switched back on afterwards without resetting Windows.
  4. On a work or school PC, ask IT to allow the Python packages."""

DLL_HELP = """\
A compiled file failed to load. Install the latest Microsoft Visual C++
Redistributable (x64) from https://aka.ms/vs/17/release/vc_redist.x64.exe,
restart the PC and start Wealthly again."""


# ---------------------------------------------------------------------------
# Error classification
# ---------------------------------------------------------------------------
def is_policy_block(exc: BaseException) -> bool:
    """True if Windows code-integrity policy refused to load a file
    (ERROR_SYSTEM_INTEGRITY_POLICY_VIOLATION = 4551)."""
    msg = str(exc).lower()
    return (getattr(exc, "winerror", None) == 4551 or "4551" in msg
            or "application control" in msg or ("policy" in msg and "block" in msg))


_KEY_PHRASES = ("application control", "dll load failed", "winerror", "original error was",
                "no module named", "error loading")


def _chain(exc: BaseException) -> list[BaseException]:
    """The exception and everything it was raised from (``raise ... from``)."""
    out: list[BaseException] = []
    while exc is not None and exc not in out:
        out.append(exc)
        exc = exc.__cause__ or exc.__context__
    return out


def describe(exc: BaseException) -> str:
    """One-line, human-readable reason. Libraries often wrap the real error in
    a long message (numpy: "IMPORTANT: PLEASE READ THIS ...") or chain it, so
    the most informative line anywhere in the chain is picked."""
    lines = [(type(e).__name__, ln.strip()) for e in _chain(exc) for ln in str(e).splitlines() if ln.strip()]
    for name, line in lines:
        if any(k in line.lower() for k in _KEY_PHRASES):
            return f"{name}: {line.replace('Original error was: ', '')}"
    return f"{lines[0][0]}: {lines[0][1]}" if lines else type(exc).__name__


# ---------------------------------------------------------------------------
# SQLAlchemy: use the pure-Python modules if the compiled ones are blocked
# ---------------------------------------------------------------------------
class _PureSourceFinder(importlib.abc.MetaPathFinder):
    """Import SQLAlchemy's optional ``*_cy`` modules from their .py source.

    SQLAlchemy 2.1 ships each Cython speed-up (e.g. ``_processors_cy.pyd``)
    next to the identical pure-Python module (``_processors_cy.py``). Python
    always prefers the compiled file; this finder, placed first on
    ``sys.meta_path``, hands out the .py file instead. Behaviour is the same,
    only slightly slower.
    """

    def find_spec(self, fullname, path=None, target=None):
        parent, _, leaf = fullname.rpartition(".")
        if not parent.startswith("sqlalchemy") or not leaf.endswith("_cy") or not path:
            return None
        for entry in path:
            source = os.path.join(entry, leaf + ".py")
            if os.path.isfile(source):
                return importlib.util.spec_from_file_location(fullname, source)
        return None


_SQLA_MODE: str | None = None


def _is_speedup_failure(exc: ImportError) -> bool:
    name = getattr(exc, "name", None) or ""
    msg = str(exc)
    return name.endswith("_cy") or "_cy:" in msg or "_cy'" in msg or "_cy " in msg


def sqlalchemy_mode() -> str | None:
    """"compiled", "pure-python", or None if SQLAlchemy hasn't been loaded."""
    return _SQLA_MODE


def ensure_sqlalchemy() -> str:
    """Import SQLAlchemy; if Windows blocks one of its compiled modules, load
    the pure-Python versions instead. Returns "compiled" or "pure-python".

    Set WEALTHLY_PURE_SQLALCHEMY=1 to always use the pure-Python modules."""
    global _SQLA_MODE
    if _SQLA_MODE:
        return _SQLA_MODE
    if os.environ.get("WEALTHLY_PURE_SQLALCHEMY") != "1":
        try:
            importlib.import_module("sqlalchemy")
            _SQLA_MODE = "compiled"
            return _SQLA_MODE
        except ImportError as exc:
            if not _is_speedup_failure(exc):
                raise                                   # not installed, or a different problem
            log.info("SQLAlchemy's compiled speed-ups could not be loaded (%s); "
                        "using its pure-Python modules instead.", describe(exc))
    # forget the half-imported package, then import it again from source
    for name in [n for n in sys.modules if n == "sqlalchemy" or n.startswith("sqlalchemy.")]:
        del sys.modules[name]
    if not any(isinstance(f, _PureSourceFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _PureSourceFinder())
    importlib.invalidate_caches()
    importlib.import_module("sqlalchemy")
    _SQLA_MODE = "pure-python"
    return _SQLA_MODE


# ---------------------------------------------------------------------------
# PyTorch is optional: without it the app runs with CAPM-only forecasts
# ---------------------------------------------------------------------------
_TORCH: tuple[bool, str | None] | None = None


def torch_status() -> tuple[bool, str | None]:
    """(available, reason) - imports PyTorch once and remembers the outcome.
    On Windows a blocked or missing DLL raises OSError, not ImportError."""
    global _TORCH
    if _TORCH is None:
        try:
            importlib.import_module("torch")
            _TORCH = (True, None)
        except Exception as exc:                        # ImportError, OSError (WinError 4551/126), ...
            reason = describe(exc)
            if any(is_policy_block(e) for e in _chain(exc)) and "Application Control" not in reason:
                reason += " (blocked by Windows Smart App Control / Application Control)"
            _TORCH = (False, reason)
            log.info("PyTorch is unavailable, the LSTM is disabled: %s", reason)
    return _TORCH


def torch_unavailable_message() -> str | None:
    ok, reason = torch_status()
    if ok:
        return None
    return (f"The LSTM is disabled because PyTorch could not be loaded ({reason}). "
            "Forecasts use the CAPM prior only. See README.md > Troubleshooting.")


# ---------------------------------------------------------------------------
# Start-up check
# ---------------------------------------------------------------------------
@dataclass
class DependencyProblem:
    module: str
    purpose: str
    required: bool
    kind: str          # "missing" | "blocked" | "dll" | "error"
    detail: str


# (import name, what it is needed for, required?)  - in import order
DEPENDENCIES: list[tuple[str, str, bool]] = [
    ("numpy", "all calculations", True),
    ("pandas", "all calculations", True),
    ("scipy", "the optimizer and risk models", True),
    ("pydantic", "the web API", True),
    ("fastapi", "the web API", True),
    ("uvicorn", "the web server", True),
    ("sqlalchemy", "the database", True),
]
LIVE_DEPENDENCIES: list[tuple[str, str, bool]] = [
    ("yfinance", "live Yahoo Finance data", True),
    ("curl_cffi", "reliable Yahoo Finance access (yfinance falls back to plain requests)", False),
    ("lxml.etree", "downloading the index member lists (a bundled list is used instead)", False),
]


def check_dependencies(live: bool = True) -> list[DependencyProblem]:
    """Import every dependency and report all problems at once (not just the first)."""
    problems: list[DependencyProblem] = []

    def add(module: str, purpose: str, required: bool, kind: str, detail: str, text: str) -> None:
        # a package that fails only because an earlier one did (pandas needs numpy)
        for p in problems:
            if p.kind != "consequence" and (p.detail == detail or f"dependency {p.module}" in text
                                            or f"import {p.module}" in text or f"'{p.module}'" in text):
                problems.append(DependencyProblem(module, purpose, required, "consequence",
                                                  f"needs {p.module}, which failed above"))
                return
        problems.append(DependencyProblem(module, purpose, required, kind, detail))

    deps = DEPENDENCIES + (LIVE_DEPENDENCIES if live else [])
    for module, purpose, required in deps:
        try:
            if module == "sqlalchemy":
                ensure_sqlalchemy()
            else:
                importlib.import_module(module)
        except Exception as exc:
            add(module, purpose, required, _kind(exc, module), describe(exc),
                "\n".join(str(e) for e in _chain(exc)))
    ok, reason = torch_status()
    if not ok:
        r = reason or ""
        kind = ("blocked" if "Application Control" in r else "missing" if "No module named 'torch'" in r
                else "dll")
        add("torch", "the LSTM forecasts (the app runs without them)", False, kind, r, r)
    return problems


def _kind(exc: BaseException, module: str) -> str:
    if any(is_policy_block(e) for e in _chain(exc)):
        return "blocked"
    if isinstance(exc, ModuleNotFoundError):
        return "missing"
    msg = "\n".join(str(e) for e in _chain(exc))
    if "DLL load failed" in msg or "WinError 126" in msg or "WinError 127" in msg or "WinError 193" in msg:
        return "dll"
    return "error"


def format_report(problems: list[DependencyProblem]) -> str:
    """Plain-text explanation for the console."""
    lines: list[str] = []
    for p in problems:
        level = "ERROR" if p.required else "warning"
        lines.append(f"  [{level}] {p.module} ({p.purpose}): {p.detail}")
    kinds = {p.kind for p in problems}
    if "blocked" in kinds:
        lines += ["", POLICY_HELP]
    if "dll" in kinds:
        lines += ["", DLL_HELP]
    if "missing" in kinds:
        lines += ["", "Some packages are not installed. Run:  python -m pip install -r requirements.txt"
                      "  (start.bat does this for you)"]
    return "\n".join(lines)
