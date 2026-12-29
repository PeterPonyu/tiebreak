"""S and AP50 carried to images without labels. Two detectors look at the same images, and each is a witness for the boxes of the other.

Labelled images of the benchmark teach how often a box is right, given its score, whether the other detector has a box of the same class at the same place, and the score of that box.
On the new images this gives every box a chance to be right and every image and class an expected number of objects. From these follow both shares at any threshold and the precision at any recall.
Their change from the benchmark to the new images is added to S and to AP50."""
import numpy as np

from .files import Objects
from .matching import _groups, hits, overlaps
from .scores import ap50, sum_of_shares

STEPS = np.r_[.01, .02, .03, .05, .07, np.arange(.1, .96, .025)]              # thresholds on the chance of a box
LEAST = .01                                                                   # boxes with a smaller chance are left out


def unlabelled(images):
    """Stands for the objects of images without labels: the image ids alone."""
    return Objects(np.unique(images), np.zeros(0, int), np.zeros(0, int), np.zeros((0, 4)), np.zeros(0, bool))


def _rising(y, weight):
    """The closest rising sequence."""
    level, mass, size = [], [], []
    for a, b in zip(y, weight):
        level.append(float(a)), mass.append(float(b)), size.append(1)
        while len(level) > 1 and level[-2] > level[-1]:
            a, b, k = level.pop(), mass.pop(), size.pop()
            level[-1], mass[-1], size[-1] = (level[-1] * mass[-1] + a * b) / (mass[-1] + b), mass[-1] + b, size[-1] + k
    return np.repeat(level, size)


def _chances(score, hit, groups=200):
    """How often a box is right near a score: mean scores of equal groups and the rising share of right boxes; straight lines between them."""
    parts = np.array_split(np.argsort(score, kind='stable'), groups)
    return np.array([score[k].mean() for k in parts]), _rising([hit[k].mean() for k in parts], [len(k) for k in parts])


def _strong(boxes, table):
    """The boxes worth looking at, and their chances by the score alone."""
    p = np.interp(boxes.score, *table)
    k = p >= LEAST
    return boxes._replace(image=boxes.image[k], category=boxes.category[k], box=boxes.box[k], score=boxes.score[k]), p[k], k


def _partners(x, y):
    """For every box of x the box of y at the same place, or -1: same image and class, an overlap of at least one half, each the other's best."""
    to = np.full(len(x.image), -1)
    for a, b in _groups(y, x):
        if len(a) and len(b):
            v = overlaps(x.box[a], y.box[b], np.zeros(len(b), bool))
            j = v.argmax(1)
            ok = (v[np.arange(len(a)), j] >= .5) & (v.argmax(0)[j] == np.arange(len(a)))
            to[a[ok]] = b[j[ok]]
    return to


def _terms(p, to, other):
    odds = lambda v: np.log(np.clip(v, .002, .998) / (1 - np.clip(v, .002, .998)))                          # noqa: E731
    seen = to >= 0
    return np.column_stack([np.ones(len(p)), odds(p), seen, np.where(seen, odds(other[np.maximum(to, 0)]) if len(other) else 0, 0)])


def _logistic(x, y):
    w = np.array([0., 1, 0, 0])
    for _ in range(25):
        q = 1 / (1 + np.exp(-np.clip(x @ w, -30, 30)))
        step = np.linalg.solve((x * (q * (1 - q))[:, None]).T @ x + 1e-3 * np.eye(4), x.T @ (y - q) - 1e-3 * w)
        w += step
        if np.abs(step).max() < 1e-6:
            break
    return w


def _lowest(image, p, q, number):
    """The lowest expected sum of the two shares over the thresholds."""
    n, best = len(number), np.inf
    for t in STEPS:
        k = p >= t
        kept, right = np.bincount(image[k], minlength=n), np.bincount(image[k], q[k], n)
        best = min(best, float(np.mean(np.where(kept > 0, 1 - right / np.maximum(kept, 1), 0) + np.maximum(number - right, 0) / np.maximum(number, 1))))
    return best


def _expected_ap50(category, p, q, number):
    """AP50 as expected from the chances, over the classes with at least one expected object."""
    out = []
    for c in np.flatnonzero(number >= 1):
        k = np.flatnonzero(category == c)
        k = k[np.argsort(-p[k], kind='stable')]
        right = np.cumsum(q[k])
        precision = np.maximum.accumulate((right / np.arange(1, len(k) + 1))[::-1])[::-1]
        out.append(np.r_[precision, 0][np.minimum(np.searchsorted(right / number[c], np.linspace(0, 1, 101)), len(k))].mean())
    return float(np.mean(out))


def _expected(n, x, y, p, r, to, back, model):
    """For both detectors on n images the lowest expected sum and the expected AP50."""
    a, b = (1 / (1 + np.exp(-_terms(u, t, v) @ w)) for u, t, v, w in ((p, to, r, model[0]), (r, back, p, model[1])))
    place, m = np.where(to >= 0, np.maximum(a, b[np.maximum(to, 0)]) if len(b) else a, a), int(max(x.category.max(initial=0), y.category.max(initial=0))) + 1      # two partners are one object
    number, of_class = (np.bincount(u, place, k) + np.bincount(v[back < 0], b[back < 0], k) for u, v, k in ((x.image, y.image, n), (x.category, y.category, m)))
    return [(_lowest(z.image, u, v, number), _expected_ap50(z.category, u, v, of_class)) for z, u, v in ((x, p, a), (y, r, b))]


def carried(objects, first, second, images, new_first, new_second):
    """For both detectors S and AP50, carried to the new images. objects, first, second: the labelled benchmark; images: the ids of the new images; new_first, new_second: the boxes there (read_boxes with unlabelled(images))."""
    tables, sides = [], []
    for boxes in (first, second):
        hit, counts = hits(objects, boxes)
        tables.append(_chances(boxes.score[counts], hit[counts].astype(float)))
        strong, p, k = _strong(boxes, tables[-1])
        sides.append((strong, p, hit[k], counts[k]))
    (x, p, hx, cx), (y, r, hy, cy) = sides
    to, back = _partners(x, y), _partners(y, x)
    model = [_logistic(_terms(u, t, v)[c], h[c].astype(float)) for u, t, v, h, c in ((p, to, r, hx, cx), (r, back, p, hy, cy))]
    before = _expected(len(objects.images), x, y, p, r, to, back, model)
    (x, p, _), (y, r, _) = (_strong(b, t) for b, t in ((new_first, tables[0]), (new_second, tables[1])))
    after = _expected(len(np.unique(images)), x, y, p, r, _partners(x, y), _partners(y, x), model)
    return [(sum_of_shares(objects, b) + v[0] - u[0], ap50(objects, b) + v[1] - u[1]) for b, u, v in zip((first, second), before, after)]
