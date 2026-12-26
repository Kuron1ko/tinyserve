"""Broken optional data/reporting packages must not block inference startup."""
from pathlib import Path
import subprocess
import sys
import unittest


BROKEN_DATA_TOOLS = '''
import importlib.abc
import importlib.machinery
import sys

class BrokenLoader(importlib.abc.Loader):
    def create_module(self, spec):
        return None
    def exec_module(self, module):
        raise ImportError("simulated broken data package: " + module.__name__)

class BrokenDataTools(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in {"pandas", "datasets"}:
            return importlib.machinery.ModuleSpec(fullname, BrokenLoader(), is_package=True)

sys.meta_path.insert(0, BrokenDataTools())
'''


class RuntimeImportsTests(unittest.TestCase):
    def run_isolated(self, code):
        result = subprocess.run([sys.executable, "-c", BROKEN_DATA_TOOLS + code],
            cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, timeout=90)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_services_and_frozen_replay_import_with_broken_data_tools(self):
        self.run_isolated('''
import serve, p_server, d_server, baseline_server, bench_pd
assert "pandas" not in sys.modules and "datasets" not in sys.modules
# Optional benchmark functions still request their dependencies explicitly.
for call in (lambda: serve.load_benchmark_prompts(None, 1, [1, 2], 0, False),
             lambda: serve.benchmark(None)):
    try:
        call()
    except ImportError as exc:
        assert "simulated broken data package" in str(exc), str(exc)
    else:
        raise AssertionError("Expected optional benchmark import to fail")
''')

    def test_environment_check_separates_core_and_optional_tools(self):
        self.run_isolated('''
from unittest.mock import patch
from contextlib import redirect_stderr
from io import StringIO
import scripts.check_env as check
# Reach the core CUDA check without importing the broken optional packages.
core_errors = StringIO()
with patch.object(sys, "platform", "linux"), patch.object(sys, "argv", ["check_env"]), \
     patch("torch.cuda.is_available", return_value=False), redirect_stderr(core_errors):
    try:
        check.main()
    except SystemExit as exc:
        assert exc.code == 1
    else:
        raise AssertionError("Expected CUDA preflight to stop")
assert "pandas" not in sys.modules and "datasets" not in sys.modules
assert "CUDA unavailable" in core_errors.getvalue(), core_errors.getvalue()
assert "simulated broken" not in core_errors.getvalue(), core_errors.getvalue()
# An explicit full-tools check must detect the bad package before CUDA checks.
optional_errors = StringIO()
with patch.object(sys, "platform", "linux"), \
     patch.object(sys, "argv", ["check_env", "--with-data-tools"]), redirect_stderr(optional_errors):
    try:
        check.main()
    except SystemExit as exc:
        assert exc.code == 1
    else:
        raise AssertionError("Expected broken optional package to stop preflight")
assert "simulated broken data package: pandas" in optional_errors.getvalue(), optional_errors.getvalue()
''')


if __name__ == "__main__":
    unittest.main()
