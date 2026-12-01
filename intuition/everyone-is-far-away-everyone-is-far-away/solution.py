import numpy as np

def keep_dims(points, labels):
    # points: the known coins, one row each, 300 scanner readings across (a numpy array)
    # labels: each coin's kind, 1 for fake and 0 for real (a numpy array)
    # return the readings to keep: a list of column numbers, e.g. [3, 41, 97]
    points = np.asarray(points, dtype=float)
    labels = np.asarray(labels)
    reals = points[labels==1]
    fakes = points[labels==0]
    real_mean = np.mean(reals, axis=0)
    fake_mean = np.mean(fakes, axis=0)
    real_var = np.var(reals, axis=0)
    fake_var = np.var(fakes, axis=0)
    scores = (fake_mean - real_mean) ** 2 / (real_var + fake_var + 1e-8)
    to_keep = np.argsort(scores)[-5:]
    return to_keep.tolist()    
