"""Windows Smart App Control / Application Control can refuse to load compiled
files that pip installed. These tests simulate that (on any OS) by making the
import of a compiled module fail exactly the way Windows reports it, and check
that the app degrades gracefully instead of refusing to start."""

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

BLOCKER = textwrap.dedent('''
    import importlib.abc, sys

    class Block(importlib.abc.MetaPathFinder):
        """Raise what Windows raises when Smart App Control blocks a file."""
        def __init__(self, names):
            self.names = names
        def find_spec(self, name, path=None, target=None):
            if name in self.names:
                if name == "torch":
                    err = OSError("[WinError 4551] An Application Control policy has blocked this file. "
                                  'Error loading "torch\\\\lib\\\\c10.dll" or one of its dependencies.')
                    err.winerror = 4551
                    raise err
                leaf = name.rpartition(".")[2]
                raise ImportError(f"DLL load failed while importing {leaf}: "
                                  "An Application Control policy has blocked this file.", name=name)
            return None
''')


def run(code: str, tmp_path: Path) -> dict:
    """Run `code` in a fresh interpreter (import state must start clean)."""
    env = {**os.environ, "WEALTHLY_DATA_DIR": str(tmp_path), "WEALTHLY_DATA_MODE": "synthetic"}
    env.pop("WEALTHLY_PURE_SQLALCHEMY", None)
    proc = subprocess.run([sys.executable, "-c", BLOCKER + textwrap.dedent(code)], cwd=ROOT, capture_output=True,
                          text=True, timeout=300, env=env)
    assert proc.returncode == 0, proc.stderr[-3000:]
    return json.loads(proc.stdout.strip().splitlines()[-1])


def test_sqlalchemy_falls_back_to_pure_python_when_blocked(tmp_path):
    out = run('''
        sys.meta_path.insert(0, Block({"sqlalchemy.engine._processors_cy", "sqlalchemy.util._collections_cy"}))
        import json, backend
        from backend._compat import sqlalchemy_mode
        from backend.database import init_db, make_engine, session_scope
        from backend.models import Security
        from sqlalchemy.orm import sessionmaker
        import sqlalchemy.engine._processors_cy as proc
        from pathlib import Path
        engine = make_engine(Path("%s") / "t.db")
        init_db(engine)
        factory = sessionmaker(engine)
        with session_scope(factory) as db:
            db.add(Security(symbol="AAPL", name="Apple"))
        with factory() as db:
            name = db.get(Security, "AAPL").name
        print(json.dumps({"mode": sqlalchemy_mode(), "file": proc.__file__, "name": name}))
    ''' % tmp_path.as_posix(), tmp_path)
    assert out["mode"] == "pure-python"
    assert out["file"].endswith("_processors_cy.py")
    assert out["name"] == "Apple"


def test_blocked_torch_disables_lstm_but_app_runs(tmp_path):
    out = run('''
        sys.meta_path.insert(0, Block({"torch"}))
        import json
        from fastapi.testclient import TestClient
        from backend._compat import check_dependencies, torch_status
        from backend.config import load_settings
        from backend.main import create_app

        problems = check_dependencies(live=False)
        settings = load_settings().with_overrides(start_background=False, start_scheduler=False)
        with TestClient(create_app(settings)) as client:
            st = client.get("/api/model/status").json()
            train = client.post("/api/model/train", json={"profile": "quick"})
            rescore = client.post("/api/model/rescore")
            fc = client.get("/api/forecast/top?n=5")
        print(json.dumps({"torch": torch_status(), "problems": [[p.module, p.kind, p.required] for p in problems],
                          "status": st, "train": [train.status_code, train.json()["detail"]],
                          "rescore": rescore.status_code, "fc": fc.status_code}))
    ''', tmp_path)
    assert out["torch"][0] is False and "Application Control" in out["torch"][1]
    assert out["problems"] == [["torch", "blocked", False]]           # only a warning: the app still starts
    assert out["status"]["torch_available"] is False and "PyTorch" in out["status"]["torch_error"]
    assert out["train"][0] == 503 and "PyTorch" in out["train"][1]
    assert out["rescore"] == 503 and out["fc"] == 200


def test_policy_block_is_recognised():
    from backend._compat import _kind, format_report, DependencyProblem, is_policy_block

    blocked = ImportError("DLL load failed while importing _multiarray_umath: "
                          "An Application Control policy has blocked this file.")
    assert is_policy_block(blocked) and _kind(blocked, "numpy") == "blocked"
    assert _kind(ModuleNotFoundError("No module named 'numpy'"), "numpy") == "missing"
    assert _kind(ImportError("DLL load failed while importing _C: The specified module could not be found."), "torch") == "dll"
    report = format_report([DependencyProblem("numpy", "all calculations", True, "blocked", str(blocked))])
    assert "Smart App Control" in report and "[ERROR] numpy" in report
