import os
from pathlib import Path

import pandas as pd
import pytest
from builders import make_frame

from ageml.llm import Broker


@pytest.fixture
def numeric_frame() -> pd.DataFrame:
    return make_frame()


@pytest.fixture(autouse=True)
def isolated_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """No test reads the developer's settings or writes to their AGE-ML folder."""
    for name in list(os.environ):
        if name.startswith("AGEML_") and not name.startswith("AGEML_OLLAMA_"):
            monkeypatch.delenv(name)
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.setenv("AGEML_TRACK", "no")
    monkeypatch.setenv("AGEML_HOME", str(tmp_path / "home"))


@pytest.fixture(autouse=True)
def no_model(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """No test looks for a model on this machine; scripted brokers are always there."""
    if "provider" not in request.keywords:
        monkeypatch.setattr(Broker, "unavailable", lambda _: "no test uses a model")
