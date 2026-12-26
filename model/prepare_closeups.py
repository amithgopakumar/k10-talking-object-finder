"""Add close-up pictures for the weakest objects (spoon, plate, book, cup):
Open Images boxes where the object runs off the edge of the picture, the way
a K10 held near an object sees it.

Pictures already in ./dataset_oi or ./dataset_more are left out, so the
photos already in Edge Impulse keep their training/testing split.
New pictures go to ./dataset_close/{training,testing}.

Usage:
  python3 prepare_closeups.py split=boxes.csv [split=boxes.csv ...] [dry]
  where split is train, validation or test, as for prepare_openimages.py.
Needs Pillow.
"""
import json
import random
import sys
from pathlib import Path

import prepare_more as more
import prepare_openimages as oi

HERE = Path(__file__).resolve().parent
# Most new pictures per object, fewest-supply first.
WANT = {"spoon": 400, "plate": 650, "book": 400, "cup": 400}


def used_ids():
    ids = set()
    for folder in ("dataset_oi", "dataset_more"):
        for split in ("training", "testing"):
            f = HERE / folder / split / "bounding_boxes.labels"
            ids |= {Path(n).stem
                    for n in json.loads(f.read_text())["boundingBoxes"]}
    return ids


def pick(sources, old):
    oi.ALLOW_TRUNCATED = True
    images = oi.read_boxes(sources)
    usable = {i: (s, b) for i, (s, b, ok) in images.items()
              if ok and len(b) <= oi.MAX_BOXES and i not in old}
    ids = sorted(usable)
    random.Random(6).shuffle(ids)
    chosen, added = {}, dict.fromkeys(WANT, 0)
    for label, most in WANT.items():
        for i in ids:
            if added[label] >= most:
                break
            if i not in chosen and any(x[0] == label for x in usable[i][1]):
                chosen[i] = usable[i]
                for x in {x[0] for x in usable[i][1]}:
                    if x in added:
                        added[x] += 1
    print(f"{len(chosen)} new pictures; pictures per object added:", added)
    return chosen


def main():
    sources = [a.split("=", 1) for a in sys.argv[1:] if "=" in a]
    if not sources:
        sys.exit(__doc__)
    chosen = pick(sources, used_ids())
    if "dry" in sys.argv:
        return
    items = [(oi.fetch, i, v) for i, v in chosen.items()]
    random.Random(7).shuffle(items)
    cut = int(len(items) * oi.TEST_SHARE)
    out = HERE / "dataset_close"
    more.write_split(out / "testing", items[:cut])
    more.write_split(out / "training", items[cut:])
    print("done:", out)


if __name__ == "__main__":
    main()
