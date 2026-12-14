"""Prepare mouse raw count tables and aligned sample metadata."""

import numpy as np
import pandas as pd

def prepare_mouse_counts(pdata):
    """Return raw gene-by-sample counts and aligned mouse metadata."""
    raw_values = pdata.X.toarray() if hasattr(pdata.X, 'toarray') else np.asarray(pdata.X)
    if not np.isfinite(raw_values).all() or (raw_values < 0).any() or not np.allclose(raw_values, np.rint(raw_values)):
        raise ValueError('Human-style mouse preprocessing requires raw nonnegative integer count sums in X.')
    if (raw_values.sum(axis=1) <= 0).any():
        raise ValueError('Mouse pseudobulks must have nonzero libraries.')
    obs = pdata.obs.copy()
    if obs.duplicated(['celltype', 'cytokine', 'rep']).any():
        raise ValueError('Mouse samples must be unique per cell type, condition, and animal.')
    index = pd.MultiIndex.from_arrays([obs['celltype'].astype(str), obs['cytokine'].astype(str), obs['rep'].astype(str)], names=['cell_type', 'cytokine', 'rep'])
    raw = pd.DataFrame(raw_values.T, index=pd.Index(pdata.var_names, name='gene'), columns=index, dtype=float)
    obs.index = index
    return raw, obs

