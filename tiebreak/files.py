"""Reads objects and boxes. Boxes are x, y, width, height from the upper left corner, as COCO writes them.

Objects: the annotation file of COCO (.json, .json.gz) or an .npz with image_id, category_id, bbox, iscrowd and all image ids as `images`.
Boxes: a result file of COCO (a list with image_id, category_id, bbox, score) or an .npz with the same four arrays."""
import gzip
import json
from collections import namedtuple
from pathlib import Path

import numpy as np

Objects = namedtuple('Objects', 'images image category box crowd')      # `image` counts from 0 in the order of `images`
Boxes = namedtuple('Boxes', 'image category box score')                 # sorted by image, best score first


def _json(path):
    data = Path(path).read_bytes()
    return json.loads(gzip.decompress(data) if data[:2] == b'\x1f\x8b' else data)


def read_objects(path, images=None):
    """`images`: only these image ids."""
    if str(path).endswith('.npz'):
        with np.load(path, allow_pickle=False) as z:
            ids, image, category, box, crowd = (z[k] for k in ('images', 'image_id', 'category_id', 'bbox', 'iscrowd'))
    else:
        d = _json(path)
        a = d['annotations']
        ids, image, category = np.array([i['id'] for i in d['images']]), np.array([o['image_id'] for o in a], dtype=np.int64), np.array([o['category_id'] for o in a], dtype=np.int64)
        box, crowd = np.array([o['bbox'] for o in a], dtype=float).reshape(-1, 4), np.array([o.get('iscrowd', 0) for o in a], dtype=bool)
    ids = np.unique(ids if images is None else np.intersect1d(ids, images))
    keep = np.isin(image, ids)
    return Objects(ids, np.searchsorted(ids, image[keep]), category[keep], box[keep].astype(float), crowd[keep].astype(bool))


def read_boxes(path, objects):
    """The boxes on the images of `objects`; at most 100 per image, as COCO counts them."""
    if str(path).endswith('.npz'):
        with np.load(path, allow_pickle=False) as z:
            image, category, box, score = (z[k] for k in ('image_id', 'category_id', 'bbox', 'score'))
    else:
        d = _json(path)
        image, category = np.array([b['image_id'] for b in d], dtype=np.int64), np.array([b['category_id'] for b in d], dtype=np.int64)
        box, score = np.array([b['bbox'] for b in d], dtype=float).reshape(-1, 4), np.array([b['score'] for b in d], dtype=float)
    keep = np.isin(image, objects.images)
    image, category, box, score = np.searchsorted(objects.images, image[keep]), category[keep], box[keep].astype(float), score[keep].astype(float)
    order = np.lexsort((-score, image))
    image, category, box, score = image[order], category[order], box[order], score[order]
    place = np.arange(len(image)) - np.searchsorted(image, image)
    keep = place < 100
    return Boxes(image[keep], category[keep], box[keep], score[keep])
