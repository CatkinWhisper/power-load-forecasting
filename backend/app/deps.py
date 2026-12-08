from functools import lru_cache

import pandas as pd

from src import config


@lru_cache(maxsize=1)
def load_features() -> pd.DataFrame:
    return pd.read_parquet(config.FEATURES_PATH)
