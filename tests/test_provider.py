"""External acceptance: a real Ollama model judges, writes a factory and runs it isolated.

Run with `AGEML_OLLAMA_URL=... AGEML_OLLAMA_MODEL=... uv run poe provider-test`; it also needs
the worker image. It says nothing about model quality beyond this one small task.
"""

import os
from pathlib import Path

import pandas as pd
import pytest
from builders import make_specification

from ageml import api
from ageml.execution import ContainerBackend


@pytest.mark.provider
def test_a_real_model_writes_a_pipeline_that_runs(
    numeric_frame: pd.DataFrame, tmp_path: Path
) -> None:
    llm = {
        "provider": "ollama",
        "base_url": os.environ["AGEML_OLLAMA_URL"],
        "model": os.environ["AGEML_OLLAMA_MODEL"],
        "seed": 0,
    }
    rule = {
        "id": "images",
        "when": {"semantic": "the feature columns are the pixels of an image"},
        "forbid": [{"step": "imputer"}],
    }
    spec = make_specification(
        llm=llm, generation={"source": "llm"}, constraints=[{**rule, "soft": True}]
    )
    report = api.run(
        numeric_frame, spec, runs_dir=tmp_path, backend=ContainerBackend("localhost/ageml-worker")
    )
    for exchange in report.exchanges:
        print(exchange.request.purpose, f"{exchange.seconds:.0f}s", exchange.failure)
    assert report.planning is not None
    print(report.planning.judgments)
    assert report.planning.judgments[0].answer is not None
    assert [g.accepted is not None for g in report.generations] == [True], report.generations
    assert report.final_evaluation is not None
    assert report.final_evaluation.status == "complete"
