import numpy as np

def asymmetric_quantize(x, bits=8):
    x = np.asarray(x, dtype=float)
    x_min = float(x.min())
    x_max = float(x.max())

    # Special case required by the problem.
    if x_max - x_min < 1e-12:
        return np.zeros_like(x, dtype=int), 1.0, 0, x.copy()

    qmin = 0
    qmax = 2**bits - 1

    scale = (x_max - x_min) / (qmax - qmin)

    zero_point = int(
        np.clip(np.round(qmin - x_min / scale), qmin, qmax)
    )

    q = np.clip(
        np.round(x / scale + zero_point),
        qmin,
        qmax
    ).astype(int)

    x_hat = scale * (q - zero_point)

    return q, scale, zero_point, x_hat