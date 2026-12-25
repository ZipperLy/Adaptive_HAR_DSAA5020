"""Explicit real-framework suite. Missing dependencies FAIL; no importorskip."""

import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys

ROOT = Path(__file__).resolve().parents[1]
os.environ["KERAS_BACKEND"] = "torch"
os.environ["KERAS_HOME"] = str(ROOT / ".keras-acceptance")
os.environ["MPLCONFIGDIR"] = str(ROOT / ".matplotlib-experiments")
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
sys.path.insert(0, str(ROOT / "src"))

import keras
import torch
import pytest

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
keras.config.set_floatx("float32")

EVIDENCE = {"purpose": "random_real_framework_functional_acceptance_not_har_experiment",
            "python": platform.python_version(), "backend": keras.backend.backend(),
            "torch": torch.__version__, "keras": keras.__version__,
            "cuda_build": torch.version.cuda, "device": "cpu", "jit": False,
            "seed": 20261223, "rtol": 1e-5, "atol": 1e-6,
            "torch_threads": torch.get_num_threads(), "cases": {}, "test_outcomes": []}


@pytest.fixture(scope="session")
def evidence():
    return EVIDENCE


def pytest_runtest_logreport(report):
    if report.when == "call" or (report.when in ("setup", "teardown") and report.failed):
        EVIDENCE["test_outcomes"].append({"nodeid": report.nodeid, "phase": report.when,
                                          "outcome": report.outcome})


def pytest_sessionfinish(session, exitstatus):
    EVIDENCE["pytest_exit_status"] = int(exitstatus)
    EVIDENCE["installed_packages"] = {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()}
    target = os.environ.get("PART3_FRAMEWORK_REPORT")
    if target:
        with Path(target).open("x", encoding="utf-8") as stream:
            json.dump(EVIDENCE, stream, indent=2, ensure_ascii=False, allow_nan=False)
