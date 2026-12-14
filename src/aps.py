"""Exact integration from the original Random Prediction Set study."""

import numpy as np


def exact_aps_inclusion_probabilities(cal_scores, base, slope, alpha):
    """Integrate label inclusion over the test draw, conditional on fitted folds.

    For each calibration row i the test score is base[i] + slope[i] * u.
    Return two probabilities: CV+ under a common uniform u, and pooled
    cross-conformal under u and an independent uniform tie randomizer.
    The CV+ rule counts calibration scores <= the candidate score. The
    second rule uses (greater + tau * (1 + equal)) / (n + 1) > alpha.
    """
    cal_scores = np.asarray(cal_scores, dtype=float)
    base = np.asarray(base, dtype=float)
    slope = np.asarray(slope, dtype=float)
    if (cal_scores.ndim != 1 or not cal_scores.size
            or base.shape != cal_scores.shape or slope.shape != cal_scores.shape):
        raise ValueError('Expected nonempty 1D arrays of equal length.')
    if not all(np.isfinite(x).all() for x in (cal_scores, base, slope)):
        raise ValueError('Scores and coefficients must be finite.')
    if np.any(slope < 0) or not 0.0 <= alpha <= 1.0:
        raise ValueError('Expected nonnegative slopes and alpha in [0, 1].')

    n = cal_scores.size
    positive = slope > 0
    constant = ~positive
    n_positive = int(np.count_nonzero(positive))
    with np.errstate(over='ignore', divide='ignore', under='ignore'):
        crossings = (cal_scores[positive] - base[positive]) / slope[positive]
    crossings = np.sort(np.clip(crossings, 0.0, 1.0))

    # One switch per row. Clipping preserves the widths on [0, 1].
    if n_positive == n:

        def clipped_order_statistic(rank):
            if rank <= 0:
                return 0.0
            if rank > n:
                return 1.0
            return float(crossings[rank - 1])

        cv_rank = int(np.ceil((1.0 - alpha) * (n + 1)))
        p_cv = clipped_order_statistic(cv_rank)

        # Integration over tau mixes two adjacent order statistics.
        cutoff = alpha * (n + 1)
        integer_part = int(np.floor(cutoff))
        fraction = cutoff - integer_part
        p_cc = fraction * clipped_order_statistic(n - integer_part) + (1.0 - fraction) * clipped_order_statistic(n - integer_part + 1)
        return (float(p_cv), float(np.clip(p_cc, 0.0, 1.0)))

    # A zero slope can create a tie over an interval of positive length.
    edges = np.concatenate(([0.0], crossings, [1.0]))
    widths = np.diff(edges)
    constant_less = np.count_nonzero(base[constant] < cal_scores[constant])
    constant_equal = np.count_nonzero(base[constant] == cal_scores[constant])
    count_less = n_positive - np.arange(n_positive + 1) + constant_less
    count_le_cal = n - count_less
    cv_in_set = count_le_cal < (1.0 - alpha) * (n + 1)
    p_cv = np.dot(widths, cv_in_set.astype(float))
    prob_tau = 1.0 - np.clip(((n + 1) * alpha - count_less) / (1 + constant_equal), 0.0, 1.0)
    p_cc = np.dot(widths, prob_tau)
    return (float(np.clip(p_cv, 0.0, 1.0)), float(np.clip(p_cc, 0.0, 1.0)))
