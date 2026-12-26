"""Build an Edge Impulse object-detection dataset from COCO for a first model.

1. Download and unzip the COCO 2017 annotations (about 240 MB) from
   http://images.cocodataset.org/annotations/annotations_trainval2017.zip
2. python3 prepare_dataset.py annotations/instances_train2017.json
3. In Edge Impulse, upload dataset/training and dataset/testing with their
   bounding_boxes.labels files.
"""
import json
import random
import sys
import urllib.request
from pathlib import Path

# COCO category name -> our label (matches the sketch and clip names)
CLASSES = {"bottle": "bottle", "cup": "cup", "cell phone": "phone",
           "book": "book", "remote": "remote"}
PER_CLASS = 200     # images per object
MIN_AREA = 0.04     # object must fill at least this share of the picture
MAX_BOXES = 4       # skip crowded pictures
TEST_SHARE = 0.2


def pick_images(coco):
    """Return {image_id: [(label, box), ...]} for usable pictures."""
    names = {c["id"]: CLASSES[c["name"]] for c in coco["categories"]
             if c["name"] in CLASSES}
    images = {i["id"]: i for i in coco["images"]}

    boxes, unusable = {}, set()
    for a in coco["annotations"]:
        label = names.get(a["category_id"])
        if label is None:
            continue
        img = images[a["image_id"]]
        area = a["bbox"][2] * a["bbox"][3] / (img["width"] * img["height"])
        # An unlabelled or tiny target object would confuse training,
        # so drop the whole picture rather than just the box.
        if a.get("iscrowd") or area < MIN_AREA:
            unusable.add(a["image_id"])
        boxes.setdefault(a["image_id"], []).append((label, a["bbox"]))

    good = [i for i, b in boxes.items()
            if i not in unusable and len(b) <= MAX_BOXES]
    random.Random(1).shuffle(good)

    chosen, count = {}, {label: 0 for label in CLASSES.values()}
    # Fill the rarest object first.
    supply = {l: sum(any(x == l for x, _ in boxes[i]) for i in good)
              for l in count}
    for label in sorted(count, key=supply.get):
        for i in good:
            if count[label] >= PER_CLASS:
                break
            if i not in chosen and any(x == label for x, _ in boxes[i]):
                chosen[i] = boxes[i]
                for x in {x for x, _ in boxes[i]}:
                    count[x] += 1
    print("images per object:", count)
    return chosen


def write_split(folder, ids, chosen, images):
    folder.mkdir(parents=True, exist_ok=True)
    labels = {}
    for n, i in enumerate(ids, 1):
        img = images[i]
        target = folder / img["file_name"]
        if not target.exists():
            part = target.with_suffix(".part")
            urllib.request.urlretrieve(img["coco_url"], part)
            part.rename(target)
        labels[target.name] = [
            {"label": label, "x": round(x), "y": round(y),
             "width": round(w), "height": round(h)}
            for label, (x, y, w, h) in chosen[i]]
        if n % 100 == 0:
            print(f"{folder.name}: {n}/{len(ids)}")
    (folder / "bounding_boxes.labels").write_text(json.dumps(
        {"version": 1, "type": "bounding-box-labels", "boundingBoxes": labels}))


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    coco = json.loads(Path(sys.argv[1]).read_text())
    chosen = pick_images(coco)
    images = {i["id"]: i for i in coco["images"]}

    ids = list(chosen)
    random.Random(2).shuffle(ids)
    cut = int(len(ids) * TEST_SHARE)
    out = Path(__file__).resolve().parent / "dataset"
    write_split(out / "testing", ids[:cut], chosen, images)
    write_split(out / "training", ids[cut:], chosen, images)
    print("done:", out)


if __name__ == "__main__":
    main()
