# tiebreak

tiebreak tells which of two object detectors with the same AP50 earns the better error guarantee.

Detectors with the same AP50 differ in what can be promised about their errors, and one number, S, settles most of these ties, on labelled images and on new images without labels. The tool reads the boxes of any detector in the format of COCO and computes

- **S**, the lowest sum, over all score thresholds, of the share of boxes that are false and the share of objects that are missed, both averaged over the images. It needs only what a COCO evaluation computes;
- **T**, the smallest tolerance in position, in sides of the detected box, at which one threshold keeps both shares at or below their limits;
- a **certificate**: with 95% confidence, both shares keep their limits on future images;
- S and AP50 **carried to new images without labels**, where the two detectors check each other's boxes.

Python 3.9 or later, NumPy and SciPy. No weights and no graphics card are needed.

## Example

Unpack `example.zip` from https://doi.org/10.6084/m9.figshare.35508184 in this folder. It holds the boxes of two public detectors on the 5,000 validation images of COCO, clean and under synthetic clouds.

Compare the two on labelled images:

```
python -m tiebreak compare --objects example/objects.npz --images example/first_half.txt \
    --boxes example/detr-r50.npz example/lw-detr-tiny.npz
```
```
2500 images
               AP50      S      T
detr-r50       58.0  0.516   0.65
lw-detr-tiny   58.1  0.528   1.42
highest AP50: lw-detr-tiny; lowest S: detr-r50; lowest T: detr-r50
```

Carry S and AP50 from labelled clean images to images under clouds, whose labels are not read:

```
python -m tiebreak carry --objects example/objects.npz --images example/first_half.txt \
    --boxes example/clean/detr-r50.npz example/clean/lw-detr-tiny.npz \
    --new-images example/second_half.txt --new-boxes example/detr-r50.npz example/lw-detr-tiny.npz
```
```
2500 labelled images, 2500 new images without labels
                  S  carried   AP50  carried
detr-r50      0.476    0.498   62.3     60.4
lw-detr-tiny  0.502    0.522   60.8     59.2
on the new images lowest S: detr-r50, by 2.3 points; highest AP50: detr-r50, by 1.2 points
```

Issue certificates from random draws of 1,500 labelled images:

```
python -m tiebreak certify --objects example/objects.npz --images example/second_half.txt \
    --boxes example/detr-r50.npz example/lw-detr-tiny.npz --times 200
```
```
detr-r50      certified in 100.0% of 200 draws, median tolerance 0.89 box sides
lw-detr-tiny  certified in 14.0% of 200 draws, median tolerance 1.99 box sides
```

## Your own detectors

Give the annotation file, for example `instances_val2017.json`, as `--objects`, and one result file per detector as `--boxes`: a list of `{"image_id": ..., "category_id": ..., "bbox": [x, y, width, height], "score": ...}`. The limits are `--false 0.25 --missed 0.25` unless you say otherwise. In Python, `tiebreak.certify(objects, boxes)` issues one certificate from all images it is given.

## Recompute the results

Unpack `source_data.zip` from the same address in this folder. `python reproduce.py` finds the ties in AP50 among 59 public detectors, counts how many of them come with different certificates, and tells how often each number names the better detector.

Images, annotations and weights are not included. They come from their owners: [COCO](https://cocodataset.org), [PASCAL VOC](http://host.robots.ox.ac.uk/pascal/VOC/), [BDD100K](https://github.com/SysCV/bdd100k-models), [DIOR-R](https://gcheng-nwpu.github.io/), [DOTA](https://captain-whu.github.io/DOTA/dataset.html) and [COCO-O](https://github.com/alibaba/easyrobust/tree/main/benchmarks/coco_o).

`python -m pytest` runs the tests. The code is under the MIT licence, the source data under CC BY 4.0. Please cite the entry in `CITATION.cff`.
