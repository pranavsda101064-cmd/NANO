/*
  Tiny int8 CNN Animal Classifier for Arduino Nano (ATmega328P, 32KB Flash, 2KB SRAM).
  Classifies 6 CIFAR-10 animal classes (bird, cat, deer, dog, frog, horse)
  from 32x32 grayscale images using pure integer arithmetic and PROGMEM weights.

  Serial protocol (115200 baud):
    - 'P'            -> replies "PONG\n"
    - 'D'            -> runs built-in test pattern and prints prediction
    - 0xAA 0x55 + 1024 int8 bytes -> runs on-chip inference and replies:
        "RES <class_id> <class_name> <time_ms> <l0>,<l1>,<l2>,<l3>,<l4>,<l5>\n"
*/

#include <Arduino.h>
#include <stdint.h>
#include <avr/pgmspace.h>
#include "model.h"

constexpr int kImgSize = 32;
constexpr int kNumClasses = 6;
const char* const kClassNames[kNumClasses] = {
  "bird", "cat", "deer", "dog", "frog", "horse"
};

// Ping-pong activation buffers (1024 + 512 = 1536 bytes SRAM)
int8_t buf_a[1024];
int8_t buf_b[512];
int8_t logits[kNumClasses];

static inline int8_t requant_i8(int32_t acc, int32_t mult, uint8_t shift, bool relu) {
  if (relu && acc < 0) return 0;
  int64_t prod = (int64_t)acc * (int64_t)mult;
  int64_t half = (int64_t)1 << (shift - 1);
  int32_t val;
  if (prod >= 0) {
    val = (int32_t)((prod + half) >> shift);
  } else {
    val = -(int32_t)(((-prod) + half) >> shift);
  }
  if (val > 127) return 127;
  if (val < -127) return -127;
  return (int8_t)val;
}

void conv2d_3x3_pgmem(
    const int8_t* in_buf, int in_h, int in_w, int in_c,
    int8_t* out_buf, int out_c,
    const int8_t* w_pgm, const int32_t* b_pgm,
    int32_t mult, uint8_t shift, int pool_size) {
  const int out_h = in_h / pool_size;
  const int out_w = in_w / pool_size;
  const int w_stride_oc = 9 * in_c;

  for (int py = 0; py < out_h; py++) {
    for (int px = 0; px < out_w; px++) {
      int out_base = (py * out_w + px) * out_c;
      for (int oc = 0; oc < out_c; oc++) {
        int32_t bias = (int32_t)pgm_read_dword(&b_pgm[oc]);
        const int8_t* w_oc_base = w_pgm + oc * w_stride_oc;
        int8_t best = -128;

        for (int dy = 0; dy < pool_size; dy++) {
          int y = py * pool_size + dy;
          for (int dx = 0; dx < pool_size; dx++) {
            int x = px * pool_size + dx;
            int32_t acc = bias;

            for (int ky = 0; ky < 3; ky++) {
              int iy = y + ky - 1;
              if (iy < 0 || iy >= in_h) continue;
              const int8_t* in_row = in_buf + iy * in_w * in_c;
              const int8_t* w_ky = w_oc_base + ky * 3 * in_c;

              for (int kx = 0; kx < 3; kx++) {
                int ix = x + kx - 1;
                if (ix < 0 || ix >= in_w) continue;
                const int8_t* in_px = in_row + ix * in_c;
                const int8_t* w_kx = w_ky + kx * in_c;

                for (int ic = 0; ic < in_c; ic++) {
                  int8_t wv = (int8_t)pgm_read_byte(&w_kx[ic]);
                  acc += (int16_t)in_px[ic] * (int16_t)wv;
                }
              }
            }

            int8_t q = requant_i8(acc, mult, shift, true);
            if (q > best) best = q;
          }
        }
        out_buf[out_base + oc] = best;
      }
    }
  }
}

int run_inference() {
  // Layer 1: 32x32x1 (buf_a) -> 8x8x8 (buf_b), fused 4x4 MaxPool
  conv2d_3x3_pgmem(buf_a, 32, 32, 1, buf_b, 8,
                   conv1_w, conv1_b, CONV1_MULT, CONV1_SHIFT, 4);

  // Layer 2: 8x8x8 (buf_b) -> 8x8x16 (buf_a)
  conv2d_3x3_pgmem(buf_b, 8, 8, 8, buf_a, 16,
                   conv2_w, conv2_b, CONV2_MULT, CONV2_SHIFT, 1);

  // Layer 3: 8x8x16 (buf_a) -> 4x4x32 (buf_b), fused 2x2 MaxPool
  conv2d_3x3_pgmem(buf_a, 8, 8, 16, buf_b, 32,
                   conv3_w, conv3_b, CONV3_MULT, CONV3_SHIFT, 2);

  // Layer 4: 4x4x32 (buf_b) -> 4x4x32 (buf_a)
  conv2d_3x3_pgmem(buf_b, 4, 4, 32, buf_a, 32,
                   conv4_w, conv4_b, CONV4_MULT, CONV4_SHIFT, 1);

  // Layer 5: FC 512 -> 6
  const int in_dim = 4 * 4 * 32;
  int best = 0;
  for (int oc = 0; oc < kNumClasses; oc++) {
    int32_t acc = (int32_t)pgm_read_dword(&fc_b[oc]);
    const int8_t* w_row = fc_w + oc * in_dim;
    for (int i = 0; i < in_dim; i++) {
      int8_t wv = (int8_t)pgm_read_byte(&w_row[i]);
      acc += (int16_t)buf_a[i] * (int16_t)wv;
    }
    logits[oc] = requant_i8(acc, FC_MULT, FC_SHIFT, false);
    if (logits[oc] > logits[best]) best = oc;
  }
  return best;
}

void fill_demo_pattern() {
  for (int y = 0; y < kImgSize; y++) {
    for (int x = 0; x < kImgSize; x++) {
      buf_a[y * kImgSize + x] = (int8_t)((x * 8) - 127);
    }
  }
}

void print_result(const __FlashStringHelper* tag, int best, unsigned long ms) {
  Serial.print(tag);
  Serial.print(' ');
  Serial.print(best);
  Serial.print(' ');
  Serial.print(kClassNames[best]);
  Serial.print(' ');
  Serial.print(ms);
  Serial.print(' ');
  for (int i = 0; i < kNumClasses; i++) {
    if (i > 0) Serial.print(',');
    Serial.print((int)logits[i]);
  }
  Serial.println();
}

bool read_exact_bytes(int8_t* dst, int count, unsigned long timeout_ms) {
  int received = 0;
  unsigned long start = millis();
  while (received < count) {
    if (Serial.available() > 0) {
      dst[received++] = (int8_t)Serial.read();
    } else if (millis() - start > timeout_ms) {
      return false;
    }
  }
  return true;
}

bool serial_active = false;
bool boot_demo_done = false;
unsigned long boot_ms = 0;

void setup() {
  Serial.begin(115200);
  delay(50);
  Serial.println(F("READY"));
  boot_ms = millis();
}

void loop() {
  if (!serial_active && !boot_demo_done && (millis() - boot_ms > 2000)) {
    boot_demo_done = true;
    fill_demo_pattern();
    unsigned long t0 = millis();
    int best = run_inference();
    unsigned long dt = millis() - t0;
    print_result(F("DEMO"), best, dt);
  }

  if (Serial.available() > 0) {
    serial_active = true;
    uint8_t b = (uint8_t)Serial.read();

    if (b == 'P') {
      Serial.println(F("PONG"));
    } else if (b == 'D') {
      fill_demo_pattern();
      unsigned long t0 = millis();
      int best = run_inference();
      unsigned long dt = millis() - t0;
      print_result(F("DEMO"), best, dt);
    } else if (b == 0xAA) {
      unsigned long t_wait = millis();
      while (Serial.available() == 0 && (millis() - t_wait < 500)) {}
      if (Serial.available() > 0 && (uint8_t)Serial.peek() == 0x55) {
        Serial.read();
        if (read_exact_bytes(buf_a, 1024, 3000)) {
          unsigned long t0 = millis();
          int best = run_inference();
          unsigned long dt = millis() - t0;
          print_result(F("RES"), best, dt);
        } else {
          Serial.println(F("ERR_TIMEOUT"));
        }
      }
    }
  }
}
