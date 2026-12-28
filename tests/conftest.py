import pandas as pd
import pytest
from builders import make_frame


@pytest.fixture
def numeric_frame() -> pd.DataFrame:
    return make_frame()
