"""Expanding-window folds with a timestamp-based embargo."""
import numpy as np
import pandas as pd
from . import config as C


def fold_masks(index, label_ok=None):
    """Yield (fold, train_mask, test_mask) boolean arrays over `index` (forecast origins).
    Train: label_time = origin+24h <= test_start - 48h. Test: origin in [start, min(end, last origin)].
    Rows without a valid label are removed by the caller (label_ok), not here."""
    idx = pd.DatetimeIndex(index)
    label_time = idx + pd.Timedelta(hours=C.HORIZON)
    ok = np.ones(len(idx), bool) if label_ok is None else np.asarray(label_ok)
    for name, start, end in C.FOLDS:
        train = (label_time <= start - pd.Timedelta(hours=C.EMBARGO)) & ok
        test = (idx >= start) & (idx <= end) & ok
        assert not (train & test).any(), "train/test overlap"
        assert idx[train].max() + pd.Timedelta(hours=C.HORIZON) <= start - pd.Timedelta(hours=C.EMBARGO)
        yield name, train, test
