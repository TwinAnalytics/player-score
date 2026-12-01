"""Guards against the weekly entry point importing modules that moved away."""
import ast
import importlib.util
from pathlib import Path

PIPELINE = Path(__file__).resolve().parents[1]


def _imported_modules(path: Path):
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            yield node.module
        elif isinstance(node, ast.Import):
            for a in node.names:
                yield a.name


def test_weekly_runner_imports_resolve():
    weekly = PIPELINE / "run_weekly_sofa.py"
    missing = [m for m in _imported_modules(weekly)
               if m.split(".")[0] in ("src", "run_multi_season_pipeline")
               and importlib.util.find_spec(m) is None]
    assert not missing, f"run_weekly_sofa imports missing modules: {missing}"


def test_run_module_targets_exist():
    text = (PIPELINE / "run_weekly_sofa.py").read_text()
    targets = {t for t in __import__("re").findall(r'run_(?:module|optional)\(\s*"(src\.[\w.]+)"', text)}
    assert targets
    for t in targets:
        assert (PIPELINE / (t.replace(".", "/") + ".py")).exists(), t
