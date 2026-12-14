"""Reproducible, paired simulation adapted from the research notebooks."""

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, train_test_split
from threadpoolctl import threadpool_limits

from .aps import exact_aps_inclusion_probabilities


@dataclass
class Trial:
    x: np.ndarray
    y: np.ndarray
    test: np.ndarray
    truth: np.ndarray
    u_cal: np.ndarray
    u_test: np.ndarray
    tau: np.ndarray
    split_seed: int


def draw_trial(run, *, seed=2027, center_seed=354, core=10, noise=90, sigma=0.5):
    """Keep four unit-length class centers fixed. Redraw all rows and uniforms."""
    centers = np.random.RandomState(center_seed).randn(4, core)
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    rng = np.random.default_rng(np.random.SeedSequence([seed, run]))
    y = rng.permutation(np.repeat(np.arange(4), 75))
    x = np.column_stack((centers[y] + sigma * rng.normal(size=(300, core)),
                         rng.normal(size=(300, noise))))
    split_seed = int(rng.integers(2**31))
    train, test = train_test_split(np.arange(300), test_size=100,
                                   stratify=y, random_state=split_seed)
    return Trial(x[train], y[train], x[test], y[test], rng.random(200),
                 rng.random(100), rng.random(100), split_seed)


def offsets(probs):
    """Probability mass before each label in descending order, ties by label index."""
    order = np.argsort(-probs, axis=-1, kind="stable")
    sorted_p = np.take_along_axis(probs, order, axis=-1)
    before = np.zeros_like(sorted_p)
    before[..., 1:] = sorted_p.cumsum(axis=-1)[..., :-1]
    return np.take_along_axis(before, order.argsort(axis=-1), axis=-1)


def fold_scores(trial, k):
    """Score each training row only with the model that held it out."""
    n = len(trial.y)
    scores, owner = np.empty(n), np.empty(n, dtype=int)
    predictions = []
    folds = KFold(k, shuffle=True, random_state=trial.split_seed)
    with threadpool_limits(limits=1):
        for fold, (fit, val) in enumerate(folds.split(trial.x)):
            model = LogisticRegression(solver="lbfgs", max_iter=300)
            model.fit(trial.x[fit], trial.y[fit])
            p = model.predict_proba(trial.x[val])
            s = offsets(p) + trial.u_cal[val, None] * p
            scores[val] = s[np.arange(len(val)), trial.y[val]]
            owner[val] = fold
            predictions.append(model.predict_proba(trial.test))
    probs = np.stack(predictions)
    return scores, owner, offsets(probs), probs


def evaluate(trial, k, alpha=0.1):
    """Return per-case inclusion indicators and integrated probabilities.

    The same u is shared across candidate labels and fold models for a test row.
    Empty sets are allowed. The archived genomic study used a different policy.
    """
    cal, owner, base, slope = fold_scores(trial, k)
    shape = (len(trial.truth), slope.shape[-1])
    cv, cc = (np.empty(shape, bool) for _ in range(2))
    cv_int, cc_int = (np.empty(shape) for _ in range(2))
    for j, (u, tau) in enumerate(zip(trial.u_test, trial.tau)):
        a, b = base[owner, j], slope[owner, j]
        s = a + u * b
        # Evaluate the original decisions independently of the integration code.
        larger = (cal[:, None] > s).sum(axis=0)
        ties = (cal[:, None] == s).sum(axis=0)
        cv[j] = len(cal) - larger < (1 - alpha) * (len(cal) + 1)
        cc[j] = (larger + tau * (1 + ties)) / (len(cal) + 1) > alpha
        for y in range(shape[1]):
            cv_int[j, y], cc_int[j, y] = exact_aps_inclusion_probabilities(
                cal, a[:, y], b[:, y], alpha
            )
    return {"CV+": (cv, cv_int), "Cross-Conformal": (cc, cc_int)}


def run_study(repeats=12, folds=(5, 10), **options):
    """One paired row per method, run and K. Reuse the trial across K."""
    for run in range(repeats):
        trial = draw_trial(run, **options)
        ix = np.arange(len(trial.truth)), trial.truth
        for k in folds:
            for method, (discrete, integrated) in evaluate(trial, k).items():
                yield dict(run=run, folds=k, method=method,
                           discrete_coverage=discrete[ix].mean(),
                           integrated_coverage=integrated[ix].mean(),
                           discrete_size=discrete.sum(axis=1).mean(),
                           integrated_size=integrated.sum(axis=1).mean())
