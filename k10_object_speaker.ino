// K10 talking object finder.
//   Button A: say what is in view, where it is, and roughly how far.
//   Button B: distance from the ultrasonic sensor, if one is fitted.
// Edge Impulse (FOMO) names the object. On a fixed, tilted stand the camera
// gives near / middle / far from the object's height in the picture.
// Not yet compiled or tested. See README.md.

#include "unihiker_k10.h"
#include "edgeImpulse_vision.h"
#include "DFRobot_URM09.h"

UNIHIKER_K10 k10;
edgelmpulse_vision vision;   // the library spells it "edgelmpulse" (small L)
DFRobot_URM09 ranger;

const int   MAX_DETECTIONS = 10;
const int   LOOKS          = 5;     // frames checked per button press
const int   VOTES_NEEDED   = 3;     // same object in this many frames
const float MIN_SCORE      = 0.30;  // raise if it names things wrongly
const int   FRAME_WIDTH    = 240;   // check against serial x values
const int   CLIP_GAP_MS    = 1800;  // longer than the clips that are chained

// Camera distance zones: true only if the K10 sits on a fixed, tilted stand.
// Calibrate both values from the serial "y=" output (see README.md).
const bool  FIXED_STAND    = true;
const int   NEAR_Y         = 160;   // lower in the picture than this: near
const int   FAR_Y          = 80;    // higher in the picture than this: far

// Must match the Edge Impulse labels and the clip file names.
const char* OBJECTS[] = {"bottle", "cup", "phone", "keys", "glasses", "plate",
                         "spoon", "book", "remote", "bag", "shoe", "chair"};
const int   OBJECT_COUNT = sizeof(OBJECTS) / sizeof(OBJECTS[0]);

sEdgeData detections[MAX_DETECTIONS];
bool hasRanger = false;

void show(const String& text) {
  k10.canvas->canvasClear();
  k10.canvas->canvasText(text, 1, 0x0000FF);
  k10.canvas->updateCanvas();
  Serial.println(text);
}

void say(const String& name) {
  String path = "S:/" + name + ".wav";
  k10.playTFCardAudio(path);
  delay(CLIP_GAP_MS);
}

// Median of five readings in cm, or -1 if there is no usable echo.
int readDistance() {
  if (!hasRanger) return -1;
  int r[5];
  int n = 0;
  for (int i = 0; i < 5; i++) {
    ranger.measurement();
    delay(60);
    int d = ranger.getDistance();
    if (d < 2 || d > 500) continue;
    int j = n++;
    while (j > 0 && r[j - 1] > d) { r[j] = r[j - 1]; j--; }
    r[j] = d;
  }
  return n >= 3 ? r[n / 2] : -1;
}

// Distances are spoken in rough steps, which are easier to use than numbers.
void sayDistance(int cm) {
  if (cm < 0) { say("no_distance"); return; }
  Serial.printf("distance %d cm\n", cm);
  if      (cm < 25)  say("very_close");
  else if (cm < 40)  say("cm30");
  else if (cm < 65)  say("cm50");
  else if (cm < 90)  say("cm80");
  else if (cm < 125) say("m1");
  else if (cm < 175) say("m1_5");
  else if (cm < 250) say("m2");
  else               say("far");
}

void identify() {
  int   votes[OBJECT_COUNT] = {0};
  float xSum[OBJECT_COUNT]  = {0};
  float ySum[OBJECT_COUNT]  = {0};

  say("looking");

  for (int look = 0; look < LOOKS; look++) {
    vision.request();
    delay(200);
    int count = vision.getAllDetections(detections, MAX_DETECTIONS);
    bool counted[OBJECT_COUNT] = {false};

    for (int i = 0; i < count && i < MAX_DETECTIONS; i++) {
      float score = detections[i].value;
      if (score > 1.0) score /= 100.0;
      Serial.printf("%s score=%.2f x=%d y=%d\n",
                    String(detections[i].label).c_str(), score,
                    (int)detections[i].x,
                    (int)(detections[i].y + detections[i].height / 2.0));
      if (score < MIN_SCORE) continue;

      for (int k = 0; k < OBJECT_COUNT; k++) {
        if (!counted[k] && String(detections[i].label) == OBJECTS[k]) {
          counted[k] = true;
          votes[k]++;
          xSum[k] += detections[i].x + detections[i].width / 2.0;
          ySum[k] += detections[i].y + detections[i].height / 2.0;
        }
      }
    }
  }

  // Work out each side first: the ultrasonic sensor cannot tell two objects
  // apart, so it is used only when exactly one object is straight ahead.
  const char* side[OBJECT_COUNT] = {nullptr};
  int found = 0, ahead = 0;
  for (int k = 0; k < OBJECT_COUNT; k++) {
    if (votes[k] < VOTES_NEEDED) continue;
    float x = xSum[k] / votes[k];
    side[k] = x < FRAME_WIDTH / 3     ? "left"
            : x > FRAME_WIDTH * 2 / 3 ? "right"
                                      : "ahead";
    found++;
    if (String(side[k]) == "ahead") ahead++;
  }

  if (found == 0) {
    show("Not sure");
    say("not_sure");
    return;
  }

  int cm = !FIXED_STAND && ahead == 1 ? readDistance() : -1;

  for (int k = 0; k < OBJECT_COUNT; k++) {
    if (!side[k]) continue;
    show(String(OBJECTS[k]) + " - " + side[k]);
    say(OBJECTS[k]);
    say(side[k]);
    if (FIXED_STAND) {
      float y = ySum[k] / votes[k];
      say(y >= NEAR_Y ? "near" : y >= FAR_Y ? "middle" : "far");
    } else if (cm > 0 && String(side[k]) == "ahead") {
      sayDistance(cm);
    }
  }
}

// Lists I2C devices. Run once with the sensor unplugged (see README.md).
void scanI2C() {
  Serial.print("I2C devices:");
  for (int a = 8; a < 120; a++) {
    Wire.beginTransmission(a);
    if (Wire.endTransmission() == 0) Serial.printf(" 0x%02X", a);
  }
  Serial.println();
}

void setup() {
  Serial.begin(115200);
  k10.begin();
  k10.initScreen(2);
  k10.creatCanvas();
  k10.initSDFile();
  k10.initBgCamerImage();
  k10.setBgCamerImage(true);

  scanI2C();
  hasRanger = ranger.begin();
  if (hasRanger) ranger.setModeRange(MEASURE_MODE_PASSIVE, MEASURE_RANG_500);
  else Serial.println("No distance sensor; naming objects only.");

  show("A: find  B: distance");
  say("ready");
}

void loop() {
  if (k10.buttonA->isPressed()) {
    identify();
    while (k10.buttonA->isPressed()) delay(20);  // one press, one answer
  } else if (k10.buttonB->isPressed()) {
    sayDistance(readDistance());
    while (k10.buttonB->isPressed()) delay(20);
  }
  delay(20);
}
