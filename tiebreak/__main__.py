"""Commands: compare (AP50, S and T of detectors on labelled images), carry (S and AP50 of two detectors carried to images without labels) and certify (certificates from random draws of labelled images)."""
import argparse
from pathlib import Path

import numpy as np

from . import ap50, carried, read_boxes, read_objects, repeat, smallest_tolerance, sum_of_shares, unlabelled


def main():
    p = argparse.ArgumentParser(prog='python -m tiebreak', description=__doc__)
    s = p.add_subparsers(dest='command', required=True)
    for name, words in (('compare', 'AP50, S and T of every detector'), ('certify', 'how often a certificate is issued, and at which tolerance')):
        q = s.add_parser(name, help=words)
        q.add_argument('--objects', required=True, help='annotations in the format of COCO, or .npz')
        q.add_argument('--boxes', required=True, nargs='+', help='one result file per detector')
        q.add_argument('--images', help='text file with the ids of the images to use')
        q.add_argument('--false', type=float, default=.25, help='limit for the mean share of false boxes')
        q.add_argument('--missed', type=float, default=.25, help='limit for the mean share of missed objects')
    q.add_argument('--labelled', type=int, default=1500, help='labelled images per certificate')
    q.add_argument('--times', type=int, default=1000, help='number of random draws')
    q.add_argument('--error', type=float, default=.05, help='probability that the promise is false')
    q = s.add_parser('carry', help='S and AP50 of two detectors, carried from the labelled benchmark to images without labels')
    q.add_argument('--objects', required=True, help='annotations of the benchmark')
    q.add_argument('--images', help='text file with the ids of the images of the benchmark to use')
    q.add_argument('--boxes', required=True, nargs=2, help='result files of the two detectors on the benchmark')
    q.add_argument('--new-images', required=True, help='text file with the ids of the new images')
    q.add_argument('--new-boxes', required=True, nargs=2, help='result files of the two detectors on the new images, in the same order')
    a = p.parse_args()
    objects = read_objects(a.objects, np.loadtxt(a.images, dtype=np.int64) if a.images else None)
    names = [Path(b).name.split('.')[0] for b in a.boxes]
    wide = max(map(len, names))
    if a.command == 'compare':
        print('%d images\n%s   AP50      S      T' % (len(objects.images), ' ' * wide))
        rows = []
        for name, b in zip(names, a.boxes):
            boxes = read_boxes(b, objects)
            rows.append((ap50(objects, boxes), sum_of_shares(objects, boxes), smallest_tolerance(objects, boxes, a.false, a.missed)))
            print('%-*s  %5.1f  %.3f  %5s' % (wide, name, 100 * rows[-1][0], rows[-1][1], '%.2f' % rows[-1][2] if np.isfinite(rows[-1][2]) else 'none'))
        print('highest AP50: %s; lowest S: %s; lowest T: %s' % (names[int(np.argmax([r[0] for r in rows]))], *(names[int(np.argmin([r[k] for r in rows]))] for k in (1, 2))))
    elif a.command == 'carry':
        new = unlabelled(np.loadtxt(a.new_images, dtype=np.int64))
        old = [read_boxes(b, objects) for b in a.boxes]
        after = carried(objects, *old, new.images, *(read_boxes(b, new) for b in a.new_boxes))
        print('%d labelled images, %d new images without labels\n%s      S  carried   AP50  carried' % (len(objects.images), len(new.images), ' ' * wide))
        for name, b, v in zip(names, old, after):
            print('%-*s  %.3f    %.3f   %4.1f     %4.1f' % (wide, name, sum_of_shares(objects, b), v[0], 100 * ap50(objects, b), 100 * v[1]))
        (s, m), (r, n) = after
        print('on the new images lowest S: %s, by %.1f points; highest AP50: %s, by %.1f points' % (names[int(r < s)], 100 * abs(s - r), names[int(n > m)], 100 * abs(m - n)))
    else:
        for name, b in zip(names, a.boxes):
            c = repeat(objects, read_boxes(b, objects), a.labelled, a.times, a.false, a.missed, a.error)
            r = [x.tolerance for x in c if x.tolerance is not None]
            print('%-*s  certified in %.1f%% of %d draws%s' % (wide, name, 100 * len(r) / len(c), len(c), ', median tolerance %.2f box sides' % np.median(r) if r else ''))


if __name__ == '__main__':
    main()
