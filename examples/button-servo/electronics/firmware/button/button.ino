// Hold the button on D2 (to GND, internal pull-up): the servo goes to 90 deg.
#include <Servo.h>
Servo s;
bool was = false;
void setup() { s.attach(9); pinMode(2, INPUT_PULLUP); Serial.begin(115200); }
void loop() {
  bool down = digitalRead(2) == LOW;
  if (down != was) { Serial.println(down ? "pressed" : "released"); was = down; }
  s.write(down ? 90 : 0);
  delay(2);
}
