"""Reproducible train / val / test split by episode, shared by every world model.

Splitting by episode (never by frame) avoids temporal leakage. The split depends only on the
number of episodes and the seed, so a dataset with the same episodes gives every model the
same held-out test episodes.
"""
import numpy as np


def split_episodes(episodes, seed=0, val_frac=0.075, test_frac=0.075):
    """Split an episode list reproducibly into (train, val, test) lists, each in the original order."""
    rng = np.random.default_rng(seed=seed)
    indices = rng.permutation(len(episodes))
    n_test = max(1, round(test_frac * len(episodes)))
    n_val = max(1, round(val_frac * len(episodes)))
    test_idx = sorted(indices[:n_test].tolist())
    val_idx = sorted(indices[n_test : n_test + n_val].tolist())
    train_idx = sorted(indices[n_test + n_val :].tolist())
    return (
        [episodes[i] for i in train_idx],
        [episodes[i] for i in val_idx],
        [episodes[i] for i in test_idx],
    )
