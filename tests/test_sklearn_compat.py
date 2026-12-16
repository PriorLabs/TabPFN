#  Copyright (c) Prior Labs GmbH 2026.

from __future__ import annotations

import numpy as np
import pandas as pd

from tabpfn.misc._sklearn_compat import is_pandas_df


def test__is_pandas_df__true_only_for_dataframes() -> None:
    frame = pd.DataFrame({"a": [1, 2]})

    assert is_pandas_df(frame)
    assert not is_pandas_df(frame["a"])
    assert not is_pandas_df(np.array([[1], [2]]))
