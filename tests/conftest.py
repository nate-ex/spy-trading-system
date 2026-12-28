import pandas as pd
import pytest

from trading.engines import TouchEngine
from trading.features import build_dataset
from trading.live import audit, ipc
from trading.synthetic import make_bars


@pytest.fixture(autouse=True)
def isolated_files(tmp_path, monkeypatch):
    monkeypatch.setattr(audit, "LOG_DIR", tmp_path / "logs")
    monkeypatch.setattr(ipc, "DIR", tmp_path / "run")


@pytest.fixture(scope="session")
def data() -> pd.DataFrame:
    return build_dataset(make_bars(days=60, edge_bps=0.1, seed=1))


@pytest.fixture(scope="session")
def engine(data) -> TouchEngine:
    return TouchEngine().fit(data[data["time"] < "2022-03-01"], horizons=(5,))
