"""
Tests of ma_replan_devel, run from ma_replan_devel:
python3 -m pytest tests -m "not slow"   # unit tests, seconds
python3 -m pytest tests                 # also the runs of token_replan (slow, minutes)
"""
import os
import subprocess
import sys

import pytest

DEVEL_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if DEVEL_DIR not in sys.path:
    sys.path.insert(0, DEVEL_DIR)


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: runs of experiments/token_replan.py, minutes")


def run_python(code: str, timeout: float = 900.0) -> str:
    """
    Run code in a new python process from ma_replan_devel: run_variant sets the globals of shared_plans.py, which
    would leak from one test into the next in the same process
    """
    result = subprocess.run([sys.executable, "-c", code], cwd=DEVEL_DIR, capture_output=True, text=True,
                            timeout=timeout)
    if result.returncode != 0:
        pytest.fail(f"process failed:\n{result.stdout[-3000:]}\n{result.stderr[-3000:]}")
    return result.stdout


def run_python_parallel(codes, timeout: float = 900.0):
    """
    run_python for several codes at the same time
    :return: stdout of each
    """
    procs = [subprocess.Popen([sys.executable, "-c", c], cwd=DEVEL_DIR, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, text=True) for c in codes]
    outs = []
    for p in procs:
        out, err = p.communicate(timeout=timeout)
        if p.returncode != 0:
            pytest.fail(f"process failed:\n{out[-3000:]}\n{err[-3000:]}")
        outs.append(out)
    return outs
