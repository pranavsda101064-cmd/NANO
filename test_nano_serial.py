"""
Verify and benchmark the embedded int8 CNN running on the physical Arduino Nano via serial.

Loads CIFAR-10 animal test images from test_bundle.npz, sends them over COM3 at 115200 baud,
checks bit-exact logit parity against the PC integer simulator, and measures real hardware accuracy
and inference latency.
"""

import argparse
import time
import numpy as np
import serial

ANIMAL_CLASSES = ["bird", "cat", "deer", "dog", "frog", "horse"]


def wait_for_ready(ser, timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        line = ser.readline().decode("ascii", errors="ignore").strip()
        if line == "READY":
            return True
    # Fallback ping
    ser.reset_input_buffer()
    ser.write(b"P")
    ser.flush()
    line = ser.readline().decode("ascii", errors="ignore").strip()
    return line == "PONG"


def infer_on_nano(ser, img_i8):
    """Send 32x32 int8 image to Nano and parse: RES <cls> <name> <ms> <l0,...,l5>."""
    payload = img_i8.astype(np.int8).tobytes()
    assert len(payload) == 1024
    ser.write(b"\xAA\x55")
    # Send in 64-byte chunks with tiny pacing to guarantee zero UART RX overrun
    for i in range(0, 1024, 64):
        ser.write(payload[i:i + 64])
        ser.flush()
        time.sleep(0.002)

    deadline = time.time() + 5.0
    while time.time() < deadline:
        line = ser.readline().decode("ascii", errors="ignore").strip()
        if line.startswith("RES "):
            parts = line.split()
            pred = int(parts[1])
            name = parts[2]
            ms = int(parts[3])
            logits = np.array([int(x) for x in parts[4].split(",")], dtype=np.int8)
            return pred, name, ms, logits
        elif line.startswith("ERR_"):
            raise RuntimeError(f"Arduino reported error: {line}")
    raise TimeoutError("Timed out waiting for RES from Arduino Nano")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", default="COM3")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--per-class", type=int, default=25, help="Images per class to test on hardware (25*6=150)")
    args = parser.parse_args()

    bundle = np.load("test_bundle.npz")
    images = bundle["images"]          # (6000, 32, 32) int8
    labels = bundle["labels"]          # (6000,) int64
    sample_logits = bundle["sample_logits"]  # (20, 6) int8
    full_sim_acc = float(bundle["int8_acc"][0])

    print(f"Loaded test_bundle.npz | Full 6,000-image int8 simulator accuracy: {full_sim_acc:.4f}")
    print(f"Connecting to Arduino Nano on {args.port} at {args.baud} baud...")

    with serial.Serial(args.port, args.baud, timeout=1.0) as ser:
        time.sleep(2.0)  # Arduino auto-reset on DTR
        if not wait_for_ready(ser):
            raise RuntimeError("Arduino Nano did not respond with READY/PONG")
        print("Connected to Arduino Nano! Checking bit-exact parity on first 20 test images...")

        exact_matches = 0
        for i in range(len(sample_logits)):
            pred, name, ms, hw_logits = infer_on_nano(ser, images[i])
            if np.array_equal(hw_logits, sample_logits[i]):
                exact_matches += 1
            else:
                print(f"  Mismatch at idx {i}: hw={hw_logits.tolist()} sim={sample_logits[i].tolist()}")
        print(f"Bit-exact logit parity: {exact_matches}/{len(sample_logits)}")

        # Stratified hardware accuracy benchmark
        selected_indices = []
        for cls_id in range(len(ANIMAL_CLASSES)):
            cls_idx = np.where(labels == cls_id)[0][:args.per_class]
            selected_indices.extend(cls_idx.tolist())

        total = len(selected_indices)
        print(f"\nRunning hardware inference benchmark on {total} CIFAR-10 animal test images...")
        correct = 0
        class_correct = np.zeros(len(ANIMAL_CLASSES), dtype=int)
        class_total = np.zeros(len(ANIMAL_CLASSES), dtype=int)
        conf_mat = np.zeros((len(ANIMAL_CLASSES), len(ANIMAL_CLASSES)), dtype=int)
        latencies = []

        t_start = time.time()
        for n, idx in enumerate(selected_indices, 1):
            pred, name, ms, _ = infer_on_nano(ser, images[idx])
            gt = int(labels[idx])
            latencies.append(ms)
            class_total[gt] += 1
            conf_mat[gt, pred] += 1
            if pred == gt:
                correct += 1
                class_correct[gt] += 1
            if n % 30 == 0 or n == total:
                print(f"  Progress: {n:3d}/{total} | running acc = {correct/n:.3f} | last={ANIMAL_CLASSES[gt]}->pred:{name} ({ms} ms)")

        elapsed = time.time() - t_start
        print("\n=== Arduino Nano Hardware Test Summary ===")
        print(f"Hardware test accuracy ({total} images): {correct/total:.4f} ({correct}/{total})")
        print(f"Mean on-chip inference latency: {np.mean(latencies):.1f} ms (min={np.min(latencies)} ms, max={np.max(latencies)} ms)")
        print(f"Total benchmark time (incl. serial transfer): {elapsed:.1f}s")
        print("\nPer-class hardware accuracy:")
        for c_id, c_name in enumerate(ANIMAL_CLASSES):
            print(f"  {c_name:6s}: {class_correct[c_id]:2d}/{class_total[c_id]:2d} ({class_correct[c_id]/class_total[c_id]:.3f})")
        print("\nConfusion matrix (rows=true, cols=pred):")
        header = "       " + " ".join(f"{c:>5s}" for c in ANIMAL_CLASSES)
        print(header)
        for r, c_name in enumerate(ANIMAL_CLASSES):
            row_str = " ".join(f"{conf_mat[r, c]:5d}" for c in range(len(ANIMAL_CLASSES)))
            print(f"{c_name:6s} {row_str}")


if __name__ == "__main__":
    main()
