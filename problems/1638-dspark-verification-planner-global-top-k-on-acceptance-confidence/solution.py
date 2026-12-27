import numpy as np


def marginal_values(conf):
    """Compute cumulative probabilities without modifying conf."""
    values = np.asarray(conf, dtype=float)

    if values.size == 0:
        return values.copy()

    return np.cumprod(values, axis=1)


def plan_verification(conf, budget):
    """Select draft positions with the highest marginal values."""
    values = marginal_values(conf)

    lengths = [0] * len(values)
    verified = 0
    expected_accepted = 0.0

    while verified < budget:
        available = [
            s for s, seq in enumerate(values)
            if lengths[s] < len(seq)
        ]

        if not available:
            break

        # Ties go to the lowest sequence index.
        best = max(
            available,
            key=lambda s: values[s][lengths[s]]
        )

        expected_accepted += float(values[best][lengths[best]])
        lengths[best] += 1
        verified += 1

    return {
        "lengths": lengths,
        "expected_accepted": round(expected_accepted, 4),
        "verified": verified
    }


def fixed_length_plan(conf, m):
    """Verify up to the first m drafts of every sequence."""
    values = marginal_values(conf)

    lengths = [min(m, len(seq)) for seq in values]
    verified = sum(lengths)

    expected_accepted = sum(
        float(np.sum(seq[:length]))
        for seq, length in zip(values, lengths)
    )

    return {
        "lengths": lengths,
        "expected_accepted": round(float(expected_accepted), 4),
        "verified": verified
    }