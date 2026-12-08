def test_imports():
    import pandas as pd
    import numpy as np
    import torch
    import xgboost
    import prophet
    import fastapi

    assert pd.__version__
    assert torch.__version__
