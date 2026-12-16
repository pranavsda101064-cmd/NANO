# Tiny Animal Classifier for Arduino Nano (ATmega328P)

Int8-quantized 6-class animal CNN (`bird`, `cat`, `deer`, `dog`, `frog`, `horse`) trained on `32×32` grayscale CIFAR-10 images and deployed directly to a classic **Arduino Nano (ATmega328P: 32 KB Flash, 2 KB SRAM)** using a custom pure-C/AVR `int8` inference engine with weights stored in Flash (`PROGMEM`).

## Why Custom C/AVR Instead of TFLite Micro
`Arduino_TensorFlowLite` does not fit within an ATmega328P's 32 KB Flash and 2 KB SRAM. This project compiles to **23,668 bytes Flash (77%)** and **1,776 bytes SRAM (86%)** using:
- Ping-pong SRAM activation buffers (`buf_a[1024]` + `buf_b[512]`)
- Fused `Conv2D + ReLU + MaxPool` layers to avoid materializing large intermediate feature maps
- Symmetric `int8` weights (`PROGMEM`) and `int32` biases with fixed-point `(mult, shift)` requantization

## Files
- `train_animal_classifier.py` — Downloads CIFAR-10, trains the CNN with BatchNorm + Quantization-Aware Training (QAT), evaluates a bit-exact integer simulator, and generates `animal_classifier/model.h` and `test_bundle.npz`.
- `animal_classifier/animal_classifier.ino` — Pure-C/AVR `int8` inference firmware with a `115200` baud serial test protocol.
- `animal_classifier/model.h` — Generated `PROGMEM` weights and quantization parameters (`18,496` bytes / `18.06 KB`).
- `test_nano_serial.py` — Streams CIFAR-10 test images to the Arduino Nano over serial, verifies bit-exact logit parity, and benchmarks hardware accuracy and latency.

## Usage

### 1. Train & Export (PC)
```bash
pip install torch torchvision numpy
python train_animal_classifier.py
```

### 2. Compile & Upload (Arduino Nano)
```bash
arduino-cli compile --fqbn arduino:avr:nano animal_classifier
arduino-cli upload -p COM3 --fqbn arduino:avr:nano animal_classifier
```

### 3. Hardware Accuracy & Parity Test
```bash
pip install pyserial numpy
python test_nano_serial.py --port COM3 --per-class 25
```

## Measured Results
- **Float test accuracy (6,000 CIFAR-10 animal images):** `71.15%`
- **QAT test accuracy (6,000 images):** `71.47%`
- **Bit-exact `int8` simulator accuracy (6,000 images):** `71.60%` (`4,296 / 6,000`)
- **ATmega328P hardware logit parity:** `20 / 20` bit-exact matches
- **On-chip hardware accuracy (150 stratified test images, 25/class):** `67.33%` (`101 / 150`)
- **On-chip inference latency (16 MHz ATmega328P):** `2,833.5 ms` mean (`2,810–2,859 ms`)
