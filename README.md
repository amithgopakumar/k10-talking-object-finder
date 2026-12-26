# K10 Talking Object Finder

A handheld aid for people with visual impairment, built on the UNIHIKER K10. Press a button and it says what it sees, which side it is on and roughly how far: "bottle, on the left, near".

![Talking Object Finder](images/cover.png)

**Status: work in progress.** The sketch has not yet been compiled or run on a K10. The current Edge Impulse model was trained on web photos only and scores a test F1 of 0.31, which is not reliable enough to use. See [Model training](#model-training) for the numbers and the next steps.

| Button | What it does |
|---|---|
| A | Names the objects in view and their side, with a rough distance |
| B | Distance only, from the optional ultrasonic sensor |

## How it works

| Job | Done by |
|---|---|
| Which object, and left / ahead / right | Edge Impulse FOMO model on the K10 camera |
| Rough distance on a fixed stand | Height of the object in the camera picture |
| Distance when handheld (optional) | URM09 ultrasonic sensor |
| Speaking | Voice clips on the TF card |

The sketch looks at 5 frames per press and names an object only if at least 3 frames agree. If nothing passes, it says "not sure".

**Why not measure distance with the camera alone?** One camera needs the object's size in the picture to judge distance, and FOMO [outputs only object centres](https://docs.edgeimpulse.com/studio/projects/learning-blocks/blocks/object-detection/fomo), not boxes. On a fixed, tilted stand, nearer objects appear lower in the picture, which is enough for near / middle / far.

## Parts

| Part | Use |
|---|---|
| UNIHIKER K10 | Camera, screen, speaker, buttons |
| TF (microSD) card | Voice clips |
| USB-C power bank | Power |
| Fixed stand, tilted at the table | Default distance mode |
| Robotics & Power IO Extender ([DFR1231](https://wiki.dfrobot.com/dfr1231/)), optional | I2C port and 5 V power for the sensor |
| Gravity URM09 ultrasonic sensor, I2C ([SEN0304](https://wiki.dfrobot.com/sen0304/)), optional | Distance when handheld |

No custom PCB is needed: everything is a ready-made board joined with plug-in cables.

## Wiring

![Wiring](images/wiring.png)

- **Default (fixed stand):** the K10 on its own, powered from its USB-C port. No extender or sensor.
- **Handheld with distance:** slot the K10 into the IO extender. Plug the URM09 into one of the extender's 3.3 V I2C ports with the 4-pin Gravity cable: VCC to +, GND to -, C to SCL, D to SDA. Power the extender from Type-C **or** MicroUSB, never both. Set `FIXED_STAND` to `false` in the sketch and mount the sensor just below the camera, facing the same way.

**Check for an I2C address clash first.** The URM09 uses address `0x11` by default, which some audio chips also use. Unplug the sensor, start the sketch and read the `I2C devices:` line on the serial monitor. If `0x11` is listed, change the sensor's address (its wiki shows the register) and pass the new one to `ranger.begin()`.

## Build steps

1. Arduino IDE 1.8.19 with the UNIHIKER K10 board package. Enable "USB CDC on Boot".
2. Install [edgeImpulse_vision](https://github.com/YeezB/edgeImpulse_vision), [unihiker_k10_webcam](https://github.com/YeezB/unihiker_k10_webcam) and [DFRobot_URM09](https://github.com/DFRobot/DFRobot_URM09).
3. Train the model (below), deploy it from Edge Impulse as an Arduino library, install it, and replace `conv.cpp` and `depthwise_conv.cpp` as the [DFRobot guide](https://community.dfrobot.com/makelog-318126.html) describes.
4. Record the voice clips listed in [sounds/README.md](sounds/README.md) and copy them to the top level of the TF card.
5. Upload `k10_object_speaker.ino` and open the Serial Monitor at 115200.

### Settings in the sketch

| Setting | Default | Notes |
|---|---|---|
| `MIN_SCORE` | 0.30 | Lowest score that counts as a detection. The current model is cautious: on the test photos it did best at 0.2 to 0.3. Expect wrong names at this level; raise it on the K10 until they are rare. Keep the threshold in Edge Impulse (Model testing, Set thresholds) at or below this value, or weaker detections may never reach the sketch. It is 0.2 in this project. |
| `LOOKS`, `VOTES_NEEDED` | 5, 3 | Frames per press, and how many must agree |
| `FIXED_STAND` | `true` | `false` for handheld use with the ultrasonic sensor |
| `NEAR_Y`, `FAR_Y` | 160, 80 | Placeholders until you calibrate (below) |
| `FRAME_WIDTH` | 240 | Check against the `x` values on the serial monitor |
| `OBJECTS` | 12 names | Must match the Edge Impulse labels. The current model knows 8 of them; keys, bag, shoe and chair need your own photos. |

### Calibrate the fixed stand

1. Fix the camera's height and tilt. Lay a ruler on the table, pointing away.
2. Put an object where "near" should end (say 30 cm). Press A and note `y=` on the serial monitor. Set `NEAR_Y` to it.
3. Do the same where "far" should begin (say 60 cm) and set `FAR_Y`.

Tall objects have a higher centre than flat ones, so they may read farther than they are. Recalibrate if the stand moves.

## Model training

The model is an Edge Impulse object detection project: 160 x 160 RGB input (squash), FOMO MobileNetV2 0.35, 80 training cycles, learning rate 0.001, trained on GPU. Objects: book, bottle, cup, glasses, phone, plate, remote, spoon.

![Results](images/results.png)

Screenshots from the Edge Impulse project:

![Model testing](images/ei_model_testing.png)

*Model testing on the 1,394 test photos, float32 model: precision 0.47, recall 0.23, F1 0.31. "Accuracy" here counts a photo as right only when every object in it is found, so it is low (14.85%).*

![Confusion matrix](images/ei_confusion_matrix.png)

*Validation set, int8 model (the version that runs on the K10), default threshold: most objects are missed and counted as background. The bottom row is the F1 score per object.*

**What the rounds showed**

- Lowering the confidence threshold from 0.5 to 0.2 raised the test F1 more than any extra data did. The model is cautious: when it names something it is right about half the time, but it misses most objects.
- Growing the web-photo set from 1,487 to 5,585 photos, including close-ups, did not raise the score on the same test photos (0.31 before and after).
- Glasses and phone do best. Book, plate, spoon and remote are near zero. FOMO marks only object centres and suits small objects of similar size, so large close-up objects such as a plate or book are hard for it.

**Next steps**

1. Photos from the K10 camera itself: about 40 or more per object, on a real table in real light. This should help more than any web dataset.
2. Start with 4 or 5 objects, then add more.
3. Consider an image classifier ("what is in front of the camera?") if left / right is not needed.

### Scripts that build the training data

The photos are not in this repository. These scripts download them and write Edge Impulse `bounding_boxes.labels` files. They need Python 3 and Pillow.

| Script | What it builds |
|---|---|
| `model/prepare_dataset.py` | First round from COCO 2017 (bottle, cup, phone, book, remote) |
| `model/prepare_openimages.py` | Open Images set, about 260 photos per object, `dataset_oi/` |
| `model/prepare_more.py` | More Open Images photos (up to 800 per object) plus a COCO top-up for remote and spoon, `dataset_more/` |
| `model/prepare_closeups.py` | Close-up photos where the object runs off the edge, for spoon, plate, book and cup, `dataset_close/` |

Each script skips photos already used by the earlier ones, so the training and test photos already in Edge Impulse stay separate.

1. Download the Open Images box files (`oidv6-train-annotations-bbox.csv`, `validation-annotations-bbox.csv`, `test-annotations-bbox.csv`) from the [Open Images download page](https://storage.googleapis.com/openimages/web/download_v7.html), and the [COCO 2017 annotations](https://cocodataset.org/#download).
2. Run, from the `model` folder:

```bash
python3 prepare_openimages.py train=oidv6-train-annotations-bbox.csv validation=validation-annotations-bbox.csv test=test-annotations-bbox.csv
python3 prepare_more.py coco=instances_train2017.json train=oidv6-train-annotations-bbox.csv validation=validation-annotations-bbox.csv test=test-annotations-bbox.csv
python3 prepare_closeups.py train=oidv6-train-annotations-bbox.csv validation=validation-annotations-bbox.csv test=test-annotations-bbox.csv
```

Add `dry` to any of them to print the counts without downloading.

3. Upload each folder with the Edge Impulse CLI and your project's API key:

```bash
edge-impulse-uploader --api-key YOUR_API_KEY --category training dataset_oi/training/*.jpg
edge-impulse-uploader --api-key YOUR_API_KEY --category testing dataset_oi/testing/*.jpg
```

**Data licences.** Open Images annotations are CC BY 4.0 (Google); the images are listed as CC BY 2.0, and each image's licence should be checked before reuse. COCO annotations are CC BY 4.0; the images belong to their Flickr owners. Only the scripts are shared here, not the photos.

## Check on your board

| Assumption | How to check |
|---|---|
| Clips play as 16 kHz, 16-bit mono WAV | Press A and listen |
| Card paths start with `S:/` | No sound at all means check this first |
| Detection `x` runs from 0 to about 240 | Watch serial values with an object at each edge |
| Score is 0 to 1 or 0 to 100 | Watch serial values |
| Distance is right | Compare button B with a tape measure at 30 cm, 1 m and 2 m |

## Limits

- It recognises only the objects it was trained on.
- The ultrasonic sensor hears the nearest surface ahead, not necessarily the object named.
- Small, flat, soft or angled things (keys, a spoon, cloth) may give no echo or a wrong one.
- It does not detect hazards and does not replace a white cane. Do not use it to tell medicines apart.

Before anyone relies on it: try each object 20 times in new places and count correct, wrong and "not sure". Then test with visually impaired users, with their consent, and change what they find awkward.

## Repository layout

```
k10_object_speaker.ino   Arduino sketch for the K10
images/                  Cover, wiring diagram, results, Edge Impulse screenshots, code screenshot
model/                   Scripts that build the Edge Impulse training data
sounds/README.md         Voice clips to record for the TF card
```

## Licence

Code: [MIT](LICENSE).
