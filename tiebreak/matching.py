"""Which boxes find an object: by overlap, as COCO's evaluation decides it, and by distance, as the certificate does."""
import numpy as np


def _groups(objects, boxes):
    """For every image and class: the places of its boxes, best score first, and of its objects."""
    key = lambda x: x.image * 100_000 + x.category                                                                  # noqa: E731
    a, b = key(boxes), key(objects)
    oa, ob = np.argsort(a, kind='stable'), np.argsort(b, kind='stable')
    sa, sb = a[oa], b[ob]
    for k in np.unique(np.concatenate([sa, sb])):
        yield oa[np.searchsorted(sa, k):np.searchsorted(sa, k, 'right')], ob[np.searchsorted(sb, k):np.searchsorted(sb, k, 'right')]


def overlaps(box, other, crowd):
    """Intersection over union; for a crowd region, over the area of the box."""
    w = np.minimum(box[:, None, 0] + box[:, None, 2], other[None, :, 0] + other[None, :, 2]) - np.maximum(box[:, None, 0], other[None, :, 0])
    h = np.minimum(box[:, None, 1] + box[:, None, 3], other[None, :, 1] + other[None, :, 3]) - np.maximum(box[:, None, 1], other[None, :, 1])
    both = np.clip(w, 0, None) * np.clip(h, 0, None)
    a, b = (box[:, 2] * box[:, 3])[:, None], (other[:, 2] * other[:, 3])[None]
    return both / np.maximum(np.where(crowd[None], a, a + b - both), 1e-12)


def hits(objects, boxes, least=.5):
    """For every box: does it find an object at this overlap, and does it count at all? Boxes on crowd regions do not count."""
    hit, counts = np.zeros(len(boxes.image), bool), np.ones(len(boxes.image), bool)
    for d, o in _groups(objects, boxes):
        if not len(d) or not len(o):
            continue
        o = o[np.argsort(objects.crowd[o], kind='stable')]
        crowd, taken = objects.crowd[o], np.zeros(len(o), bool)
        v = overlaps(boxes.box[d], objects.box[o], crowd)
        for i in range(len(d)):
            best, m = min(least, 1 - 1e-10), -1
            for j in range(len(o)):
                if taken[j] and not crowd[j]:
                    continue
                if m >= 0 and not crowd[m] and crowd[j]:
                    break
                if v[i, j] >= best:
                    best, m = v[i, j], j
            if m >= 0:
                taken[m] = True
                hit[d[i]], counts[d[i]] = not crowd[m], not crowd[m]
    return hit, counts


def distances(box, other):
    """Wasserstein distance between the two boxes as Gaussians, in sides of a square as large as the detected box."""
    c = (box[:, None, :2] + box[:, None, 2:] / 2) - (other[None, :, :2] + other[None, :, 2:] / 2)
    s = box[:, None, 2:] - other[None, :, 2:]
    return np.sqrt((c ** 2).sum(-1) + (s ** 2).sum(-1) / 4) / np.sqrt(box[:, 2] * box[:, 3])[:, None]


def _radii(edges, n_boxes, n_objects):
    """Pairs are added from the closest to the farthest; the distances at which one more box and object can be paired."""
    of_box, of_object, by_box, by_object, out = {}, {}, {}, {}, []

    def free_object(o, seen):
        """New partners that free the object o, or None."""
        if o not in of_object:
            return []
        b = of_object[o]
        for q in by_box[b]:
            if q not in seen:
                seen.add(q)
                rest = free_object(q, seen)
                if rest is not None:
                    return rest + [(b, q)]
        return None

    def free_box(b, seen):
        """New partners that free the box b, or None."""
        if b not in of_box:
            return []
        o = of_box[b]
        for q in by_object[o]:
            if q not in seen:
                seen.add(q)
                rest = free_box(q, seen)
                if rest is not None:
                    return rest + [(q, o)]
        return None

    for r, b, o in edges:                                                    # a larger pairing has to use the new pair
        one = free_object(o, {o})
        two = free_box(b, {b}) if one is not None else None
        by_box.setdefault(b, []).append(o)
        by_object.setdefault(o, []).append(b)
        if two is not None:
            for p, q in one + two + [(b, o)]:
                of_box[p], of_object[q] = q, p
            out.append(r)
            if len(out) == min(n_boxes, n_objects):
                break
    return out


def found_within(objects, boxes, thresholds, largest, beyond=False):
    """For every threshold on the score: image and distance of each further pair, the number of kept boxes per image, and once the number of objects per image.
    At a tolerance r an image has as many disjoint pairs as distances up to r. Crowd regions are no objects here.
    Pairs farther apart than `largest` are left out or, with `beyond`, counted at an infinite distance."""
    n = len(objects.images)
    real = ~objects.crowd & (objects.box[:, 2:].min(1) > 0) if len(objects.box) else np.zeros(0, bool)
    objects = objects._replace(image=objects.image[real], category=objects.category[real], box=objects.box[real], crowd=objects.crowd[real])
    kept = np.stack([np.bincount(boxes.image[boxes.score >= t], minlength=n) for t in thresholds])
    number = np.bincount(objects.image, minlength=n)
    image, radius = [[] for _ in thresholds], [[] for _ in thresholds]
    for d, o in _groups(objects, boxes):
        if not len(d) or not len(o):
            continue
        i, score = int(objects.image[o[0]]), boxes.score[d]
        far = distances(boxes.box[d], objects.box[o])
        far = np.where(far <= largest, far, np.inf)
        a, b = np.nonzero(far <= (np.inf if beyond else largest))
        order = np.argsort(far[a, b], kind='stable')
        edges, before = [(float(far[a[k], b[k]]), int(a[k]), int(b[k])) for k in order], {}
        for j, t in enumerate(thresholds):
            m = int((score >= t).sum())                                      # the boxes are sorted by score: the first m are kept
            if m == 0:
                break
            if m not in before:
                before[m] = _radii([e for e in edges if e[1] < m], m, len(o))
            image[j] += [i] * len(before[m])
            radius[j] += before[m]
    return [np.array(v, dtype=int) for v in image], [np.array(v, dtype=float) for v in radius], kept, number
