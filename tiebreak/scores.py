"""AP50 as COCO computes it, and the two numbers that break its ties."""
import numpy as np

from .matching import found_within, hits

THRESHOLDS = np.round(np.arange(.05, .951, .025), 3)                          # 37 thresholds on the score
TOLERANCES = np.unique(np.r_[np.linspace(0, .75, 251), np.linspace(.75, 2.5, 51)])      # 301 tolerances in box sides


def ap50(objects, boxes):
    """Average precision at an overlap of one half, over the classes that occur."""
    hit, counts = hits(objects, boxes)
    out = []
    for c in np.unique(objects.category[~objects.crowd]):
        total = int((objects.category[~objects.crowd] == c).sum())
        k = np.flatnonzero((boxes.category == c) & counts)
        k = k[np.argsort(-boxes.score[k], kind='stable')]
        good = np.cumsum(hit[k])
        precision = np.maximum.accumulate((good / np.arange(1, len(k) + 1))[::-1])[::-1] if len(k) else np.zeros(0)
        at = np.searchsorted(good / total, np.linspace(0, 1, 101))
        out.append(np.r_[precision, 0][np.minimum(at, len(precision))].mean())
    return float(np.mean(out))


def sum_of_shares(objects, boxes, steps=1000):
    """S: the lowest sum, over the thresholds on the score, of the mean share of false boxes and the mean share of missed objects per image.
    A hit is COCO's own match at an overlap of one half."""
    n = len(objects.images)
    hit, counts = hits(objects, boxes)
    image, score, hit = boxes.image[counts], boxes.score[counts], hit[counts]
    number, best = np.bincount(objects.image[~objects.crowd], minlength=n), 2.
    for t in np.unique(np.quantile(score[hit], np.linspace(0, 1, steps))) if hit.any() else ():
        kept = score >= t
        d, found = np.bincount(image[kept], minlength=n), np.bincount(image[kept & hit], minlength=n)
        best = min(best, float(np.mean((d - found) / np.maximum(d, 1) + (number - found) / np.maximum(number, 1))))
    return best


def share_curves(objects, boxes, thresholds=THRESHOLDS, tolerances=TOLERANCES):
    """Mean share of false boxes and of missed objects per image, one row per threshold and one column per tolerance."""
    image, radius, kept, number = found_within(objects, boxes, thresholds, tolerances[-1])
    n, out = len(objects.images), []
    for j in range(len(thresholds)):
        e = np.searchsorted(tolerances, radius[j])
        out.append([(np.sum(v > 0) - np.cumsum(np.bincount(e, 1 / np.maximum(v[image[j]], 1), len(tolerances)))) / n for v in (kept[j], number)])
    false, missed = np.array(out).transpose(1, 0, 2)
    return false, missed


def smallest_tolerance(objects, boxes, false=.25, missed=.25, thresholds=THRESHOLDS, tolerances=TOLERANCES):
    """T: the smallest tolerance at which one threshold keeps both limits on these images; infinite if there is none."""
    f, m = share_curves(objects, boxes, thresholds, tolerances)
    k = np.flatnonzero(((f <= false) & (m <= missed)).any(0))
    return float(tolerances[k[0]]) if len(k) else float('inf')
