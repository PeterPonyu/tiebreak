"""The certificate: with high probability the mean share of false boxes and the mean share of missed objects per image both keep their limit on future images.

A quarter of the labelled images chooses the threshold on the score. The others walk from the largest tolerance down and test both shares at every step (betting test of Waudby-Smith and Ramdas);
the last tolerance that passes is certified. No correction for the number of steps is needed: a false promise would have to pass the largest tolerance at which it is false."""
import math
from collections import namedtuple

import numpy as np
from scipy.stats import binom

from .matching import found_within
from .scores import THRESHOLDS, TOLERANCES

Certificate = namedtuple('Certificate', 'threshold tolerance')                # tolerance None: no certificate


def _p_value(mean, n, limit):
    """Hoeffding and Bentkus: p-value for a mean of n shares that should be at most `limit`. Used for the choice of the threshold only."""
    if mean >= limit:
        return 1.
    d = (mean * math.log(mean / limit) if mean > 0 else 0.) + (1 - mean) * math.log((1 - mean) / (1 - limit))
    return min(1., math.exp(-n * d), math.e * float(binom.cdf(math.ceil(n * mean - 1e-9), n, limit)))


def _threshold(tune, n, found, limits, error):
    """The threshold whose shares on the tuning images would certify the smallest tolerance with n images, at a fifth of the error level.
    If this leaves several: the one whose larger share is smaller when boxes count at any distance, then the higher one."""
    image, radius, kept, number = found
    mine, best = np.zeros(len(number), bool), None
    mine[tune] = True
    for j in range(len(kept)):
        m = mine[image[j]]
        i, r = image[j][m], radius[j][m]
        order = np.argsort(r, kind='stable')
        i, r = i[order], r[order]
        shares = [np.r_[(v[tune] > 0).sum(), (v[tune] > 0).sum() - np.cumsum(1 / np.maximum(v[i], 1))] / len(tune) for v in (kept[j], number)]
        states = np.r_[0, np.flatnonzero(np.r_[r[1:] > r[:-1], True]) + 1] if len(r) else np.array([0])            # after all pairs at one distance
        ok = lambda s: max(_p_value(v[s], n, a) for v, a in zip(shares, limits)) <= error / 5                    # noqa: E731,B023
        lo, hi, tolerance = 0, len(states) - 1, math.inf
        if ok(states[hi]):
            while lo < hi:
                mid = (lo + hi) // 2
                lo, hi = (lo, mid) if ok(states[mid]) else (mid + 1, hi)
            tolerance = 0. if states[lo] == 0 else float(r[states[lo] - 1])
        rank = (tolerance, max(v[-1] for v in shares), -j)
        if best is None or rank < best[0]:
            best = (rank, j)
    return best[1]


def _passes(y, limit, error, cap=.75):
    """The betting test on a table of shares, one row per image in the order of drawing, one column per tolerance: is the mean below the limit?"""
    n, need = len(y), math.log(1 / error)
    before, seen = np.zeros((1, y.shape[1])), np.arange(1, n + 1)[:, None]
    mean = np.minimum((.5 + np.cumsum(y, 0)) / (seen + 1), 1)
    spread = (.25 + np.vstack([before, np.cumsum((y - mean) ** 2, 0)[:-1]])) / seen
    bet = np.minimum(cap / (1 - limit), np.sqrt(2 * need / (n * spread)))
    return np.cumsum(np.log1p(bet * (limit - y)), 0).max(0) >= need


def _walk(j, test, found, limits, error, tolerances):
    image, radius, kept, number = found
    table = np.zeros((len(number), len(tolerances)))
    e = np.searchsorted(tolerances, radius[j])
    near = e < len(tolerances)
    np.add.at(table, (image[j][near], e[near]), 1)
    table = table.cumsum(1)[test]
    ok = np.ones(len(tolerances), bool)
    for v, limit in zip((kept[j], number), limits):
        w = v[test][:, None]
        ok &= _passes(np.where(w > 0, 1 - table / np.maximum(w, 1), 0), limit, error)
    u = len(tolerances)
    while u > 0 and ok[u - 1]:
        u -= 1
    return None if u == len(tolerances) else float(tolerances[u])


def _one(labelled, found, limits, error, thresholds, tolerances):
    a = len(labelled) // 4
    j = _threshold(labelled[:a], len(labelled) - a, found, limits, error)
    return Certificate(float(thresholds[j]), _walk(j, labelled[a:], found, limits, error, tolerances))


def certify(objects, boxes, false=.25, missed=.25, error=.05, seed=0, thresholds=THRESHOLDS, tolerances=TOLERANCES):
    """One certificate from all images of `objects`, in random order."""
    found = found_within(objects, boxes, thresholds, 2 * tolerances[-1], beyond=True)
    return _one(np.random.default_rng(seed).permutation(len(objects.images)), found, (false, missed), error, thresholds, tolerances)


def repeat(objects, boxes, labelled=1500, times=1000, false=.25, missed=.25, error=.05, seed=0, thresholds=THRESHOLDS, tolerances=TOLERANCES):
    """Certificates from `times` random draws of `labelled` images; the same draws for every detector."""
    found = found_within(objects, boxes, thresholds, 2 * tolerances[-1], beyond=True)
    return [_one(np.random.default_rng([seed, k]).permutation(len(objects.images))[:labelled], found, (false, missed), error, thresholds, tolerances) for k in range(times)]
