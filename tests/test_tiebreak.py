"""python -m pytest tests      (or: python tests/test_tiebreak.py)"""
import math
import sys
from itertools import permutations
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from tiebreak import ap50, carried, certificate, read_boxes, read_objects, smallest_tolerance, sum_of_shares, unlabelled, witness  # noqa: E402
from tiebreak.files import Boxes, Objects  # noqa: E402
from tiebreak.matching import _radii, distances, found_within, hits  # noqa: E402

needs_example = pytest.mark.skipif(not (HERE / "example").exists(), reason="example.zip is not unpacked")


def scene(objects, boxes, images=1):
    """objects: (image, class, x, y, w, h[, crowd]); boxes: (image, class, x, y, w, h, score)."""
    o, b = np.array([(*v, 0)[:7] for v in objects], float).reshape(-1, 7), np.array(sorted(boxes, key=lambda v: (v[0], -v[6])), float).reshape(-1, 7)
    return Objects(np.arange(images), o[:, 0].astype(int), o[:, 1].astype(int), o[:, 2:6], o[:, 6].astype(bool)), Boxes(b[:, 0].astype(int), b[:, 1].astype(int), b[:, 2:6], b[:, 6])


def largest_pairing(allowed):
    a = allowed if allowed.shape[0] <= allowed.shape[1] else allowed.T
    return max(sum(a[i, p] for i, p in enumerate(q)) for q in permutations(range(a.shape[1]), a.shape[0]))


def test_pairs_against_all_pairings():
    rng = np.random.default_rng(1)
    for _ in range(300):
        d = rng.random((rng.integers(1, 6), rng.integers(1, 6))).round(1)                 # rounded: equal distances occur
        edges = sorted((float(d[a, b]), a, b) for a in range(d.shape[0]) for b in range(d.shape[1]))
        r = _radii(edges, *d.shape)
        for t in np.unique(d):
            assert sum(v <= t for v in r) == largest_pairing(d <= t)


def test_distance_of_a_shift():
    box = np.array([[0., 0., 10., 10.]])
    assert math.isclose(distances(box, box + [[10 / 3, 0, 0, 0]])[0, 0], 1 / 3)            # a third of a side along one side: an overlap of one half
    assert distances(box, box)[0, 0] == 0


def test_hits_follow_the_scores_and_leave_out_crowds():
    o, b = scene([(0, 1, 0, 0, 10, 10), (0, 1, 50, 50, 40, 40, 1)], [(0, 1, 0, 0, 10, 10, .9), (0, 1, 1, 0, 10, 10, .8), (0, 1, 55, 55, 10, 10, .7), (0, 2, 0, 0, 10, 10, .6)])
    hit, counts = hits(o, b)
    assert hit.tolist() == [True, False, False, False] and counts.tolist() == [True, True, False, True]


def test_numbers_of_a_small_example():
    o, b = scene([(0, 1, 0, 0, 10, 10), (1, 1, 0, 0, 10, 10), (1, 1, 100, 0, 10, 10)], [(0, 1, 0, 0, 10, 10, .9), (1, 1, 0, 0, 10, 10, .8), (1, 1, 104, 0, 10, 10, .7)], images=2)
    assert math.isclose(ap50(o, b), 67 / 101)                                              # two of three objects found, no false box above them
    assert math.isclose(sum_of_shares(o, b), .25)                                          # without the third box: nothing false, half of the objects of one image missed
    assert smallest_tolerance(o, b) == 0                                                   # the same threshold: a quarter missed, none false
    assert math.isclose(smallest_tolerance(o, b, .1, .1), .402)                            # the third box lies 0.4 box sides away; the next step of the grid is 0.402
    assert smallest_tolerance(*scene([(0, 1, 0, 0, 10, 10)], [(0, 2, 0, 0, 10, 10, .9)])) == math.inf


def test_betting_test():
    rng = np.random.default_rng(2)
    assert certificate._passes(np.zeros((200, 1)), .25, .05)[0] and not certificate._passes(np.full((200, 1), .25), .25, .05)[0]
    wrong = np.mean([certificate._passes((rng.random((300, 40)) < .25).astype(float), .25, .05).mean() for _ in range(50)])
    assert wrong <= .05                                                                    # at the limit itself the promise would be false


def test_draws_and_thresholds():
    image, radius, kept, number = found_within(*scene([(0, 1, 0, 0, 10, 10)], [(0, 1, 90, 0, 10, 10, .9)]), [.05], 5.)
    assert len(radius[0]) == 0 and kept[0].tolist() == [1] and number.tolist() == [1]
    assert np.isinf(found_within(*scene([(0, 1, 0, 0, 10, 10)], [(0, 1, 90, 0, 10, 10, .9)]), [.05], 5., beyond=True)[1][0]).all()


@needs_example
def test_example():
    o = read_objects(HERE / 'example/objects.npz', np.loadtxt(HERE / 'example/first_half.txt', dtype=np.int64))
    for name, ap, s, t in (('detr-r50', .5805, .5163, .648), ('lw-detr-tiny', .5814, .5279, 1.415)):
        b = read_boxes(HERE / 'example' / (name + '.npz'), o)
        assert abs(ap50(o, b) - ap) < 1e-4 and abs(sum_of_shares(o, b) - s) < 1e-4 and math.isclose(smallest_tolerance(o, b), t)


def test_partners_are_each_others_best():
    _, x = scene([], [(0, 1, 0, 0, 10, 10, .9), (0, 1, 2, 0, 10, 10, .8), (0, 2, 0, 0, 10, 10, .7), (1, 1, 0, 0, 10, 10, .6)], images=2)
    _, y = scene([], [(0, 1, 1, 0, 10, 10, .5), (0, 2, 9, 0, 10, 10, .4)], images=2)
    to, back = witness._partners(x, y), witness._partners(y, x)
    assert (to >= 0).sum() == 1 and to[to >= 0].tolist() == [0] and back.tolist() == [int(np.flatnonzero(to >= 0)[0]), -1]      # the second pair overlaps too little, the last box is alone


@needs_example
def test_unlabelled_images_of_the_example():
    o = read_objects(HERE / 'example/objects.npz', np.loadtxt(HERE / 'example/first_half.txt', dtype=np.int64))
    new = unlabelled(np.loadtxt(HERE / 'example/second_half.txt', dtype=np.int64))
    names = ('detr-r50.npz', 'lw-detr-tiny.npz')
    after = carried(o, *(read_boxes(HERE / 'example/clean' / n, o) for n in names), new.images, *(read_boxes(HERE / 'example' / n, new) for n in names))
    assert np.allclose(after, [(.49846, .60360), (.52167, .59201)], atol=1e-4)             # S and AP50 without one label of the cloudy images; their labels give the same order
