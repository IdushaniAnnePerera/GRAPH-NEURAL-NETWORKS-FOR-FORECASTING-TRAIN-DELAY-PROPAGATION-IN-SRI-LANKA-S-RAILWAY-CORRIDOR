import os
import sys
import tempfile
import warnings
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
BUNDLE = ROOT / "bundle"
sys.path.insert(0, str(ROOT / "backend"))
warnings.filterwarnings("ignore", category=FutureWarning)

# tests never touch the real state/ folder or accounts
_TMP = tempfile.mkdtemp(prefix="slrdf-test-")
os.environ["SLRDF_STATE"] = _TMP
os.environ["SLRDF_SECRET"] = "test-secret"
os.environ.pop("SLRDF_ADMIN_PASSWORD", None)


@pytest.fixture(scope="session")
def fc():
    from forecast import Forecaster
    return Forecaster(BUNDLE)


@pytest.fixture()
def ops(fc, tmp_path):
    from ops import Ops
    return Ops(fc, tmp_path)
