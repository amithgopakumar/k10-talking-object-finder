"""Add more training pictures: extra Open Images pictures for every object,
plus a COCO top-up for remote and spoon (Open Images has few of those).

Pictures already in ./dataset_oi are left out, so the photos already in
Edge Impulse keep their training/testing split. New pictures go to
./dataset_more/{training,testing} with a bounding_boxes.labels file each.

Usage:
  python3 prepare_more.py coco=instances_train2017.json split=boxes.csv [...]
  where split is train, validation or test, as for prepare_openimages.py.
  Add the word dry to only print the counts.
Needs Pillow.
"""
import io
import json
import random
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

import prepare_openimages as oi

HERE = Path(__file__).resolve().parent
PER_CLASS = 800                     # Open Images pictures per object, old ones included
COCO_EXTRA = {"remote": 500, "spoon": 500}   # most COCO pictures to add
COCO_CLASSES = {"bottle": "bottle", "cup": "cup", "cell phone": "phone",
                "book": "book", "remote": "remote", "spoon": "spoon"}
# COCO has no plate or glasses label. Skip meal scenes (likely plates) and
# pictures with a large person (likely a face with glasses): an unlabelled
# plate or pair of glasses would teach the model they are background.
COCO_SKIP = {"dining table", "pizza", "sandwich", "cake", "donut", "hot dog"}
MAX_PERSON = 0.10


def existing_ids():
    ids = set()
    for split in ("training", "testing"):
        f = HERE / "dataset_oi" / split / "bounding_boxes.labels"
        ids |= {Path(n).stem for n in json.loads(f.read_text())["boundingBoxes"]}
    return ids


def pick_openimages(sources, old):
    images = oi.read_boxes(sources)
    usable = {i: (s, b) for i, (s, b, ok) in images.items()
              if ok and len(b) <= oi.MAX_BOXES}
    labels = sorted(set(oi.CLASSES.values()))
    count = {l: 0 for l in labels}
    for i in old & set(images):
        for l in {x[0] for x in images[i][1]}:
            count[l] += 1
    print("Open Images pictures per object now:", count)

    ids = sorted(set(usable) - old)
    random.Random(3).shuffle(ids)
    supply = {l: sum(any(x[0] == l for x in usable[i][1]) for i in ids)
              for l in labels}
    chosen = {}
    for label in sorted(labels, key=supply.get):    # rarest first
        for i in ids:
            if count[label] >= PER_CLASS:
                break
            if i not in chosen and any(x[0] == label for x in usable[i][1]):
                chosen[i] = usable[i]
                for x in {x[0] for x in usable[i][1]}:
                    count[x] += 1
    print(f"Open Images: {len(chosen)} new pictures; per object after:", count)
    return chosen


def pick_coco(path):
    coco = json.loads(Path(path).read_text())
    names = {c["id"]: c["name"] for c in coco["categories"]}
    images = {i["id"]: i for i in coco["images"]}
    boxes, bad = {}, set()
    for a in coco["annotations"]:
        img = images[a["image_id"]]
        name = names[a["category_id"]]
        area = a["bbox"][2] * a["bbox"][3] / (img["width"] * img["height"])
        if name in COCO_SKIP or (name == "person" and area > MAX_PERSON):
            bad.add(a["image_id"])
        label = COCO_CLASSES.get(name)
        if label is None:
            continue
        if a.get("iscrowd") or area < oi.MIN_AREA:
            bad.add(a["image_id"])
        boxes.setdefault(a["image_id"], []).append((label, a["bbox"]))

    good = [i for i, b in boxes.items()
            if i not in bad and len(b) <= oi.MAX_BOXES]
    random.Random(4).shuffle(good)
    chosen, added = {}, dict.fromkeys(COCO_EXTRA, 0)
    for label, most in COCO_EXTRA.items():
        for i in good:
            if added[label] >= most:
                break
            if i not in chosen and any(x == label for x, _ in boxes[i]):
                chosen[i] = (images[i], boxes[i])
                for x in {x for x, _ in boxes[i]}:
                    if x in added:
                        added[x] += 1
    print(f"COCO: {len(chosen)} new pictures; remote and spoon:", added)
    return chosen


def fetch_coco(job):
    _, (info, boxes), folder = job
    target = folder / info["file_name"]
    try:
        data = urllib.request.urlopen(info["coco_url"], timeout=30).read()
        img = Image.open(io.BytesIO(data)).convert("RGB")
    except Exception as e:  # a missing picture is skipped, not fatal
        print("skip", info["file_name"], e)
        return None
    full_width = img.width
    img.thumbnail((oi.MAX_SIDE, oi.MAX_SIDE))
    img.save(target, quality=90)
    k = img.width / full_width
    return target.name, [
        {"label": label, "x": round(x * k), "y": round(y * k),
         "width": round(w * k), "height": round(h * k)}
        for label, (x, y, w, h) in boxes]


def write_split(folder, items):
    folder.mkdir(parents=True, exist_ok=True)
    labels = {}
    with ThreadPoolExecutor(8) as pool:
        results = pool.map(lambda it: it[0]((it[1], it[2], folder)), items)
        for n, result in enumerate(results, 1):
            if result:
                labels[result[0]] = result[1]
            if n % 200 == 0:
                print(f"{folder.name}: {n}/{len(items)}", flush=True)
    (folder / "bounding_boxes.labels").write_text(json.dumps(
        {"version": 1, "type": "bounding-box-labels", "boundingBoxes": labels}))


def main():
    args = [a.split("=", 1) for a in sys.argv[1:] if "=" in a]
    coco = [v for k, v in args if k == "coco"]
    sources = [(k, v) for k, v in args if k != "coco"]
    if not sources:
        sys.exit(__doc__)
    new_oi = pick_openimages(sources, existing_ids())
    new_coco = pick_coco(coco[0]) if coco else {}
    if "dry" in sys.argv:
        return

    items = ([(oi.fetch, i, v) for i, v in new_oi.items()]
             + [(fetch_coco, i, v) for i, v in new_coco.items()])
    random.Random(5).shuffle(items)
    cut = int(len(items) * oi.TEST_SHARE)
    out = HERE / "dataset_more"
    write_split(out / "testing", items[:cut])
    write_split(out / "training", items[cut:])
    print("done:", out)


if __name__ == "__main__":
    main()
