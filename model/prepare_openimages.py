"""Build an Edge Impulse object-detection dataset from Open Images.

Uses only close, clear, single-object boxes (no group, truncated or
drawing boxes) so the pictures look more like an object on a table.

Usage:
  python3 prepare_openimages.py split=boxes.csv [split=boxes.csv ...]
  where split is train, validation or test (the Open Images folder the
  images come from) and boxes.csv has the Open Images box columns.
Needs Pillow. Output goes to ./dataset_oi/{training,testing}.
"""
import csv
import io
import json
import random
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

# Open Images class id -> our label (matches the sketch and clip names)
CLASSES = {
    "/m/04dr76w": "bottle",
    "/m/02jvh9": "cup",      # mug
    "/m/02p5f1q": "cup",     # coffee cup
    "/m/050k8": "phone",
    "/m/0qjjc": "remote",
    "/m/0bt_c3": "book",
    "/m/0jyfg": "glasses",
    "/m/0cmx8": "spoon",
    "/m/050gv4": "plate",
}
PER_CLASS = 260     # pictures per object
MIN_AREA = 0.05     # box must fill at least this share of the picture
MAX_BOXES = 4       # skip crowded pictures
TEST_SHARE = 0.2
MAX_SIDE = 480      # shrink pictures; the model sees 160 px anyway
ALLOW_TRUNCATED = False   # True also keeps objects that run off the edge
URL = "http://s3.amazonaws.com/open-images-dataset/{split}/{id}.jpg"


def read_boxes(sources):
    """Return {image_id: (split, [(label, x0, y0, x1, y1), ...], ok)}."""
    images = {}
    for split, path in sources:
        with open(path, newline="") as f:
            for row in csv.reader(f):
                if not row or row[0] == "ImageID":
                    continue
                label = CLASSES.get(row[2])
                if label is None:
                    continue
                x0, x1, y0, y1 = (float(v) for v in row[4:8])
                truncated, group, depiction, inside = row[9], row[10], row[11], row[12]
                good = (row[3] == "1"
                        and (truncated == "0" or ALLOW_TRUNCATED)
                        and group == "0"
                        and depiction == "0" and inside == "0"
                        and (x1 - x0) * (y1 - y0) >= MIN_AREA)
                entry = images.setdefault(row[0], [split, [], True])
                entry[1].append((label, x0, y0, x1, y1))
                # A target object we cannot use would be left unlabelled
                # and confuse training, so drop the whole picture.
                entry[2] = entry[2] and good
    return images


def pick_images(images):
    usable = {i: (s, b) for i, (s, b, ok) in images.items()
              if ok and len(b) <= MAX_BOXES}
    ids = sorted(usable)
    random.Random(1).shuffle(ids)
    labels = sorted(set(CLASSES.values()))
    supply = {l: sum(any(x[0] == l for x in usable[i][1]) for i in ids)
              for l in labels}
    print("usable pictures per object:", supply)

    chosen, count = {}, {l: 0 for l in labels}
    for label in sorted(labels, key=supply.get):   # rarest first
        for i in ids:
            if count[label] >= PER_CLASS:
                break
            if i not in chosen and any(x[0] == label for x in usable[i][1]):
                chosen[i] = usable[i]
                for x in {x[0] for x in usable[i][1]}:
                    count[x] += 1
    print("chosen pictures per object:", count)
    return chosen


def fetch(job):
    image_id, (split, boxes), folder = job
    target = folder / f"{image_id}.jpg"
    try:
        data = urllib.request.urlopen(
            URL.format(split=split, id=image_id), timeout=30).read()
        img = Image.open(io.BytesIO(data)).convert("RGB")
    except Exception as e:  # a missing picture is skipped, not fatal
        print("skip", image_id, e)
        return None
    img.thumbnail((MAX_SIDE, MAX_SIDE))
    img.save(target, quality=90)
    w, h = img.size
    return target.name, [
        {"label": label, "x": round(x0 * w), "y": round(y0 * h),
         "width": round((x1 - x0) * w), "height": round((y1 - y0) * h)}
        for label, x0, y0, x1, y1 in boxes]


def write_split(folder, ids, chosen):
    folder.mkdir(parents=True, exist_ok=True)
    jobs = [(i, chosen[i], folder) for i in ids]
    labels = {}
    with ThreadPoolExecutor(8) as pool:
        for n, result in enumerate(pool.map(fetch, jobs), 1):
            if result:
                labels[result[0]] = result[1]
            if n % 100 == 0:
                print(f"{folder.name}: {n}/{len(ids)}", flush=True)
    (folder / "bounding_boxes.labels").write_text(json.dumps(
        {"version": 1, "type": "bounding-box-labels", "boundingBoxes": labels}))


def main():
    sources = [a.split("=", 1) for a in sys.argv[1:] if "=" in a]
    if not sources:
        sys.exit(__doc__)
    chosen = pick_images(read_boxes(sources))
    ids = list(chosen)
    random.Random(2).shuffle(ids)
    cut = int(len(ids) * TEST_SHARE)
    out = Path(__file__).resolve().parent / "dataset_oi"
    write_split(out / "testing", ids[:cut], chosen)
    write_split(out / "training", ids[cut:], chosen)
    print("done:", out)


if __name__ == "__main__":
    main()
