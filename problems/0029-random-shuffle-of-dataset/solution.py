import numpy as np

def shuffle_data(X, y, seed=None):
    rng = np.random.RandomState(seed)
    idx = rng.permutation(X.shape[0])

    return X[idx], y[idx]