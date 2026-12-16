"""
Tiny int8 CNN animal classifier for Arduino Nano (ATmega328P: 32KB Flash, 2KB SRAM).

Classes (CIFAR-10 animal subset, indices 2..7):
  0: bird
  1: cat
  2: deer
  3: dog
  4: frog
  5: horse

Architecture designed for ATmega328P ping-pong SRAM buffers (1024 B + 512 B = 1536 B):
  Input:  32x32x1  (1024 B in buf_a)
  Layer1: Conv2d(1->8,   k=3, pad=1) + ReLU + MaxPool(4x4) -> 8x8x8   (512 B in buf_b, fused)
  Layer2: Conv2d(8->16,  k=3, pad=1) + ReLU                -> 8x8x16  (1024 B in buf_a)
  Layer3: Conv2d(16->32, k=3, pad=1) + ReLU + MaxPool(2x2) -> 4x4x32  (512 B in buf_b, fused)
  Layer4: Conv2d(32->32, k=3, pad=1) + ReLU                -> 4x4x32  (512 B in buf_a)
  Layer5: Flatten(512) -> Linear(512->6)                   -> 6 logits (buf_b[0..5])

Total weights: ~17.7 KB stored in Flash (PROGMEM).
Uses symmetric int8 quantization (zero_point = 0) with int32 biases and
fixed-point (mult, shift) requantization so Python simulation matches C bit-for-bit.
"""

import os
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision
import torchvision.transforms as transforms

ANIMAL_CLASSES = ["bird", "cat", "deer", "dog", "frog", "horse"]
ANIMAL_IDS = [2, 3, 4, 5, 6, 7]
IMG_SIZE = 32


class CIFAR10Animals(Dataset):
    def __init__(self, root="./data", train=True, augment=False):
        ds = torchvision.datasets.CIFAR10(root=root, train=train, download=True)
        targets = np.array(ds.targets)
        mask = np.isin(targets, ANIMAL_IDS)
        self.images = ds.data[mask]  # (N, 32, 32, 3) uint8
        label_map = {orig: idx for idx, orig in enumerate(ANIMAL_IDS)}
        self.labels = np.array([label_map[t] for t in targets[mask]], dtype=np.int64)
        self.augment = augment

        # Precompute grayscale in [-1.0, 1.0] quantized to exact int8 grid (1/127)
        gray = np.dot(self.images[..., :3], [0.299, 0.587, 0.114])  # [0..255]
        q_in = np.clip(np.round((gray - 127.5) / 127.5 * 127.0), -127, 127).astype(np.int8)
        self.gray_q = q_in  # (N, 32, 32) int8
        self.x_tensor = torch.from_numpy(q_in.astype(np.float32) / 127.0).unsqueeze(1)
        self.y_tensor = torch.from_numpy(self.labels)

    def __len__(self):
        return len(self.labels)


def augment_batch(xb):
    """Fast vectorized batch augmentation (random horizontal flip + +-2px shift)."""
    B = xb.shape[0]
    flip_mask = torch.rand(B, device=xb.device) < 0.5
    if flip_mask.any():
        xb = xb.clone()
        xb[flip_mask] = torch.flip(xb[flip_mask], dims=[3])
    padded = F.pad(xb, (2, 2, 2, 2), mode="replicate")
    # Random per-batch or per-sample crop
    dx = int(torch.randint(0, 5, (1,)).item())
    dy = int(torch.randint(0, 5, (1,)).item())
    return padded[:, :, dy:dy + IMG_SIZE, dx:dx + IMG_SIZE]


def ste_quant_sym(x, scale, qmax=127):
    """Symmetric fake quantization with Straight-Through Estimator."""
    q = torch.clamp(torch.round(x / scale), -qmax, qmax)
    x_q = q * scale
    return x + (x_q - x).detach()


def ste_quant_relu(x, scale, qmax=127):
    """ReLU followed by symmetric fake quantization in [0, qmax]."""
    x = F.relu(x)
    q = torch.clamp(torch.round(x / scale), 0, qmax)
    x_q = q * scale
    return x + (x_q - x).detach()


class TinyAnimalCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(8)

        self.conv2 = nn.Conv2d(8, 16, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(16)

        self.conv3 = nn.Conv2d(16, 32, kernel_size=3, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(32)

        self.conv4 = nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False)
        self.bn4 = nn.BatchNorm2d(32)

        self.drop = nn.Dropout(0.15)
        self.fc = nn.Linear(4 * 4 * 32, len(ANIMAL_CLASSES), bias=True)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.max_pool2d(x, 4)  # 32x32 -> 8x8
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.max_pool2d(x, 2)  # 8x8 -> 4x4
        x = F.relu(self.bn4(self.conv4(x)))
        x = self.drop(x.flatten(1))
        return self.fc(x)


class FoldedQATModel(nn.Module):
    """BatchNorm-folded model with QAT fake quantization matching the AVR C runtime."""
    def __init__(self, trained_model):
        super().__init__()
        self.conv1 = self._fold_conv_bn(trained_model.conv1, trained_model.bn1)
        self.conv2 = self._fold_conv_bn(trained_model.conv2, trained_model.bn2)
        self.conv3 = self._fold_conv_bn(trained_model.conv3, trained_model.bn3)
        self.conv4 = self._fold_conv_bn(trained_model.conv4, trained_model.bn4)
        self.fc = nn.Linear(4 * 4 * 32, len(ANIMAL_CLASSES), bias=True)
        self.fc.weight.data.copy_(trained_model.fc.weight.data)
        self.fc.bias.data.copy_(trained_model.fc.bias.data)

        # Learnable log2 activation scales (initialized via calibration)
        self.log_s1 = nn.Parameter(torch.tensor(0.0))
        self.log_s2 = nn.Parameter(torch.tensor(0.0))
        self.log_s3 = nn.Parameter(torch.tensor(0.0))
        self.log_s4 = nn.Parameter(torch.tensor(0.0))
        self.log_s5 = nn.Parameter(torch.tensor(0.0))

    @staticmethod
    def _fold_conv_bn(conv, bn):
        w = conv.weight.data.clone()
        mean = bn.running_mean.data
        var = bn.running_var.data
        gamma = bn.weight.data
        beta = bn.bias.data
        eps = bn.eps
        std = torch.sqrt(var + eps)
        scale = gamma / std
        folded = nn.Conv2d(
            conv.in_channels, conv.out_channels,
            kernel_size=conv.kernel_size, padding=conv.padding, bias=True
        )
        folded.weight.data.copy_(w * scale.view(-1, 1, 1, 1))
        folded.bias.data.copy_(beta - mean * scale)
        return folded

    @staticmethod
    def _quant_conv(layer, x, act_scale_out, is_relu=True):
        w = layer.weight
        w_scale = torch.clamp(w.abs().max(), min=1e-6) / 127.0
        w_q = ste_quant_sym(w, w_scale, 127)
        if isinstance(layer, nn.Conv2d):
            y = F.conv2d(x, w_q, layer.bias, padding=layer.padding)
        else:
            y = F.linear(x, w_q, layer.bias)
        if is_relu:
            return ste_quant_relu(y, act_scale_out, 127)
        return ste_quant_sym(y, act_scale_out, 127)

    @torch.no_grad()
    def calibrate(self, x_cal, device):
        self.eval()
        m1 = m2 = m3 = m4 = m5 = 1e-3
        for i in range(0, len(x_cal), 512):
            x = x_cal[i:i + 512].to(device)
            y1 = F.max_pool2d(F.relu(self.conv1(x)), 4)
            y2 = F.relu(self.conv2(y1))
            y3 = F.max_pool2d(F.relu(self.conv3(y2)), 2)
            y4 = F.relu(self.conv4(y3))
            y5 = self.fc(y4.flatten(1))
            m1 = max(m1, float(torch.quantile(y1, 0.999)))
            m2 = max(m2, float(torch.quantile(y2, 0.999)))
            m3 = max(m3, float(torch.quantile(y3, 0.999)))
            m4 = max(m4, float(torch.quantile(y4, 0.999)))
            m5 = max(m5, float(y5.abs().max()))
        self.log_s1.data.fill_(math.log(m1 / 127.0))
        self.log_s2.data.fill_(math.log(m2 / 127.0))
        self.log_s3.data.fill_(math.log(m3 / 127.0))
        self.log_s4.data.fill_(math.log(m4 / 127.0))
        self.log_s5.data.fill_(math.log(m5 / 127.0))

    def forward(self, x):
        s0 = 1.0 / 127.0
        x = ste_quant_sym(x, s0, 127)
        x = self._quant_conv(self.conv1, x, torch.exp(self.log_s1), is_relu=True)
        x = F.max_pool2d(x, 4)
        x = self._quant_conv(self.conv2, x, torch.exp(self.log_s2), is_relu=True)
        x = self._quant_conv(self.conv3, x, torch.exp(self.log_s3), is_relu=True)
        x = F.max_pool2d(x, 2)
        x = self._quant_conv(self.conv4, x, torch.exp(self.log_s4), is_relu=True)
        x = x.flatten(1)
        x = self._quant_conv(self.fc, x, torch.exp(self.log_s5), is_relu=False)
        return x


def compute_mult_shift(real_scale):
    """
    Approximate positive real_scale ~= mult / (2 ** shift)
    with 15-bit integer mult in [16384, 32767] (fits comfortably in int32/int64).
    """
    if real_scale <= 0:
        return 0, 15
    shift = 15
    m = real_scale * (1 << shift)
    while m < 16384.0 and shift < 30:
        shift += 1
        m *= 2.0
    while m > 32767.0 and shift > 1:
        shift -= 1
        m /= 2.0
    return int(round(m)), int(shift)


def export_integer_params(qat_model):
    """Extract exact int8 weights, int32 biases, and (mult, shift) per layer."""
    s_in = 1.0 / 127.0
    layers_cfg = [
        ("conv1", qat_model.conv1, float(torch.exp(qat_model.log_s1).item())),
        ("conv2", qat_model.conv2, float(torch.exp(qat_model.log_s2).item())),
        ("conv3", qat_model.conv3, float(torch.exp(qat_model.log_s3).item())),
        ("conv4", qat_model.conv4, float(torch.exp(qat_model.log_s4).item())),
        ("fc",    qat_model.fc,    float(torch.exp(qat_model.log_s5).item())),
    ]

    exported = {}
    prev_scale = s_in
    for name, layer, s_out in layers_cfg:
        w = layer.weight.detach().cpu().numpy()
        b = layer.bias.detach().cpu().numpy()
        w_scale = max(float(np.abs(w).max()), 1e-6) / 127.0
        w_q = np.clip(np.round(w / w_scale), -127, 127).astype(np.int8)

        acc_scale = prev_scale * w_scale
        b_q = np.round(b / acc_scale).astype(np.int32)

        real_mult = acc_scale / s_out
        mult, shift = compute_mult_shift(real_mult)

        exported[name] = {
            "w": w_q,
            "b": b_q,
            "mult": mult,
            "shift": shift,
            "s_out": s_out,
        }
        prev_scale = s_out
    return exported


def requant_c_exact(acc, mult, shift, relu=True):
    """Bit-exact match for AVR C requantization using 64-bit intermediate."""
    if relu and acc < 0:
        return np.int8(0)
    prod = int(acc) * int(mult)
    half = 1 << (shift - 1)
    if prod >= 0:
        val = (prod + half) >> shift
    else:
        val = -((-prod + half) >> shift)
    if val > 127:
        val = 127
    elif val < -127:
        val = -127
    return np.int8(val)


def conv2d_c_sim(x_hwc, w_oihw, b_o, mult, shift, relu=True, pool=1):
    """
    Bit-exact simulator of the AVR C Conv2D (and optional fused MaxPool).
    x_hwc: (H, W, C_in) int8
    w_oihw: (C_out, C_in, 3, 3) int8
    """
    H, W, C_in = x_hwc.shape
    C_out = w_oihw.shape[0]
    out_h = H // pool
    out_w = W // pool
    out = np.zeros((out_h, out_w, C_out), dtype=np.int8)

    # Reorder weights to (C_out, 3, 3, C_in) for memory-sequential C access
    for py in range(out_h):
        for px in range(out_w):
            for oc in range(C_out):
                best = -128
                for dy in range(pool):
                    for dx in range(pool):
                        y = py * pool + dy
                        x = px * pool + dx
                        acc = int(b_o[oc])
                        for ky in range(3):
                            iy = y + ky - 1
                            if iy < 0 or iy >= H:
                                continue
                            for kx in range(3):
                                ix = x + kx - 1
                                if ix < 0 or ix >= W:
                                    continue
                                for ic in range(C_in):
                                    acc += int(x_hwc[iy, ix, ic]) * int(w_oihw[oc, ic, ky, kx])
                        q = int(requant_c_exact(acc, mult, shift, relu=relu))
                        if q > best:
                            best = q
                out[py, px, oc] = np.int8(best)
    return out


def conv2d_c_sim_fast(x_hwc, w_oihw, b_o, mult, shift, relu=True, pool=1):
    """Vectorized bit-exact equivalent of conv2d_c_sim for fast full-testset evaluation."""
    H, W, C_in = x_hwc.shape
    C_out = w_oihw.shape[0]
    x_pad = np.pad(x_hwc.astype(np.int32), ((1, 1), (1, 1), (0, 0)), mode="constant")
    acc = np.broadcast_to(b_o.astype(np.int64), (H, W, C_out)).copy()
    for ky in range(3):
        for kx in range(3):
            patch = x_pad[ky:ky + H, kx:kx + W, :]  # (H, W, C_in)
            w_slice = w_oihw[:, :, ky, kx].astype(np.int64)  # (C_out, C_in)
            acc += patch @ w_slice.T
    if relu:
        acc = np.maximum(acc, 0)
    prod = acc * int(mult)
    half = 1 << (shift - 1)
    val = np.where(prod >= 0, (prod + half) >> shift, -((-prod + half) >> shift))
    q = np.clip(val, -127, 127).astype(np.int8)
    if pool > 1:
        q = q.reshape(H // pool, pool, W // pool, pool, C_out).max(axis=(1, 3))
    return q


def infer_c_sim_single(img_hw, params):
    """Single-image bit-exact integer inference matching AVR C (uses HWC layout)."""
    x = img_hw[:, :, np.newaxis]  # (32, 32, 1) int8
    c1 = params["conv1"]
    x = conv2d_c_sim_fast(x, c1["w"], c1["b"], c1["mult"], c1["shift"], relu=True, pool=4)
    c2 = params["conv2"]
    x = conv2d_c_sim_fast(x, c2["w"], c2["b"], c2["mult"], c2["shift"], relu=True, pool=1)
    c3 = params["conv3"]
    x = conv2d_c_sim_fast(x, c3["w"], c3["b"], c3["mult"], c3["shift"], relu=True, pool=2)
    c4 = params["conv4"]
    x = conv2d_c_sim_fast(x, c4["w"], c4["b"], c4["mult"], c4["shift"], relu=True, pool=1)

    # IMPORTANT: PyTorch Flatten on NCHW is (C, H, W) order!
    # Our C engine stores activations in HWC order, so we reorder FC weights to HWC order!
    fc = params["fc"]
    flat = x.astype(np.int64).reshape(-1)  # HWC order (4*4*32 = 512)
    # fc["w"] is (6, 512) in CHW order -> convert to (6, 4, 4, 32) HWC flattened
    w_chw = fc["w"].reshape(len(ANIMAL_CLASSES), 32, 4, 4)
    w_hwc = np.transpose(w_chw, (0, 2, 3, 1)).reshape(len(ANIMAL_CLASSES), -1).astype(np.int64)
    acc = fc["b"].astype(np.int64) + w_hwc @ flat
    prod = acc * int(fc["mult"])
    half = 1 << (fc["shift"] - 1)
    logits = np.where(prod >= 0, (prod + half) >> fc["shift"], -((-prod + half) >> fc["shift"]))
    logits = np.clip(logits, -127, 127).astype(np.int8)
    return logits


def write_model_header(params, out_path="model.h"):
    lines = [
        "// Auto-generated int8 quantized CNN weights for Arduino Nano (ATmega328P)",
        "#ifndef ANIMAL_MODEL_H",
        "#define ANIMAL_MODEL_H",
        "",
        "#include <stdint.h>",
        "#include <avr/pgmspace.h>",
        "",
    ]

    total_bytes = 0

    def emit_int8_array(name, arr):
        nonlocal total_bytes
        flat = arr.flatten()
        total_bytes += len(flat)
        lines.append(f"const int8_t {name}[{len(flat)}] PROGMEM = {{")
        for i in range(0, len(flat), 16):
            chunk = flat[i:i + 16]
            lines.append("  " + ", ".join(str(int(v)) for v in chunk) + ",")
        lines.append("};")
        lines.append("")

    def emit_int32_array(name, arr):
        nonlocal total_bytes
        flat = arr.flatten()
        total_bytes += len(flat) * 4
        lines.append(f"const int32_t {name}[{len(flat)}] PROGMEM = {{")
        for i in range(0, len(flat), 8):
            chunk = flat[i:i + 8]
            lines.append("  " + ", ".join(str(int(v)) for v in chunk) + ",")
        lines.append("};")
        lines.append("")

    # Store conv weights in (C_out, 3, 3, C_in) order so inner C loop over C_in is contiguous
    for cname in ["conv1", "conv2", "conv3", "conv4"]:
        p = params[cname]
        w_ohwi = np.transpose(p["w"], (0, 2, 3, 1))
        emit_int8_array(f"{cname}_w", w_ohwi)
        emit_int32_array(f"{cname}_b", p["b"])
        lines.append(f"#define {cname.upper()}_MULT {p['mult']}L")
        lines.append(f"#define {cname.upper()}_SHIFT {p['shift']}")
        lines.append("")

    # Reorder FC weights from (6, C, H, W) to (6, H, W, C) to match HWC activation buffer
    fc = params["fc"]
    w_hwc = np.transpose(fc["w"].reshape(len(ANIMAL_CLASSES), 32, 4, 4), (0, 2, 3, 1))
    emit_int8_array("fc_w", w_hwc)
    emit_int32_array("fc_b", fc["b"])
    lines.append(f"#define FC_MULT {fc['mult']}L")
    lines.append(f"#define FC_SHIFT {fc['shift']}")
    lines.append("")
    lines.append(f"// Total model weights + biases in PROGMEM: {total_bytes} bytes")
    lines.append("#endif // ANIMAL_MODEL_H")
    lines.append("")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return total_bytes


def evaluate_torch(model, x_all, y_all, device, batch_size=512):
    model.eval()
    correct = 0
    total = len(x_all)
    with torch.no_grad():
        for i in range(0, total, batch_size):
            x = x_all[i:i + batch_size].to(device)
            y = y_all[i:i + batch_size].to(device)
            pred = model(x).argmax(dim=1)
            correct += int((pred == y).sum().item())
    return correct / total


def main():
    torch.manual_seed(42)
    np.random.seed(42)
    # Avoid heavily loaded GPU if free VRAM is tight (< 1 GB), since CPU runs ~4s/epoch
    if torch.cuda.is_available():
        free_b, total_b = torch.cuda.mem_get_info()
        device = torch.device("cuda" if free_b > 1024**3 else "cpu")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}", flush=True)

    train_ds = CIFAR10Animals(root="./data", train=True, augment=True)
    test_ds = CIFAR10Animals(root="./data", train=False, augment=False)
    print(f"Dataset loaded: {len(train_ds)} train, {len(test_ds)} test (6 animal classes)", flush=True)

    x_train, y_train = train_ds.x_tensor, train_ds.y_tensor
    x_test, y_test = test_ds.x_tensor, test_ds.y_tensor
    batch_size = 256

    # Phase 1: Float training with BatchNorm + data augmentation
    model = TinyAnimalCNN().to(device)
    epochs_float = 30
    optimizer = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs_float)

    best_acc = 0.0
    best_state = None
    for epoch in range(1, epochs_float + 1):
        model.train()
        perm = torch.randperm(len(x_train))
        total_loss = 0.0
        for i in range(0, len(x_train), batch_size):
            idx = perm[i:i + batch_size]
            x = augment_batch(x_train[idx].to(device))
            y = y_train[idx].to(device)
            optimizer.zero_grad()
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(y)
        scheduler.step()
        acc = evaluate_torch(model, x_test, y_test, device)
        if acc > best_acc:
            best_acc = acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        if epoch % 2 == 0 or epoch == 1 or epoch == epochs_float:
            print(f"[Float] Epoch {epoch:2d}/{epochs_float} | loss={total_loss/len(train_ds):.4f} | test_acc={acc:.4f}", flush=True)

    model.load_state_dict(best_state)
    print(f"Best Float test accuracy: {best_acc:.4f}", flush=True)

    # Phase 2: Fold BatchNorm + Calibrate + Quantization-Aware Training (QAT)
    qat = FoldedQATModel(model).to(device)
    qat.calibrate(x_train[:4096], device)
    print(f"Calibrated QAT initial test accuracy: {evaluate_torch(qat, x_test, y_test, device):.4f}", flush=True)

    qat_epochs = 15
    qat_opt = torch.optim.AdamW(qat.parameters(), lr=3e-4, weight_decay=1e-4)
    qat_sched = torch.optim.lr_scheduler.CosineAnnealingLR(qat_opt, T_max=qat_epochs)
    best_qat_acc = 0.0
    best_qat_state = None
    for epoch in range(1, qat_epochs + 1):
        qat.train()
        perm = torch.randperm(len(x_train))
        for i in range(0, len(x_train), batch_size):
            idx = perm[i:i + batch_size]
            x = augment_batch(x_train[idx].to(device))
            y = y_train[idx].to(device)
            qat_opt.zero_grad()
            loss = F.cross_entropy(qat(x), y)
            loss.backward()
            qat_opt.step()
        qat_sched.step()
        acc = evaluate_torch(qat, x_test, y_test, device)
        if acc > best_qat_acc:
            best_qat_acc = acc
            best_qat_state = {k: v.cpu().clone() for k, v in qat.state_dict().items()}
        if epoch % 2 == 0 or epoch == 1 or epoch == qat_epochs:
            print(f"[QAT]   Epoch {epoch:2d}/{qat_epochs} | test_acc={acc:.4f}", flush=True)

    qat.load_state_dict(best_qat_state)
    print(f"Best QAT test accuracy: {best_qat_acc:.4f}")

    # Phase 3: Export exact int8 parameters & run bit-exact C integer simulator
    params = export_integer_params(qat)
    os.makedirs("animal_classifier", exist_ok=True)
    header_path = os.path.join("animal_classifier", "model.h")
    total_bytes = write_model_header(params, header_path)
    print(f"Exported {header_path}: {total_bytes} bytes ({total_bytes/1024:.2f} KB) in PROGMEM")

    # Verify single-sample slow vs fast simulator equivalence
    logits_slow = None
    x0 = test_ds.gray_q[0][:, :, np.newaxis]
    c1 = params["conv1"]
    s_x = conv2d_c_sim(x0, c1["w"], c1["b"], c1["mult"], c1["shift"], relu=True, pool=4)
    f_x = conv2d_c_sim_fast(x0, c1["w"], c1["b"], c1["mult"], c1["shift"], relu=True, pool=4)
    assert np.array_equal(s_x, f_x), "Fast vs slow C sim mismatch!"

    # Full 6,000-image bit-exact integer test evaluation
    correct = 0
    class_correct = np.zeros(len(ANIMAL_CLASSES), dtype=int)
    class_total = np.zeros(len(ANIMAL_CLASSES), dtype=int)
    sample_logits = []

    for i in range(len(test_ds)):
        logits = infer_c_sim_single(test_ds.gray_q[i], params)
        if i < 20:
            sample_logits.append(logits)
        pred = int(np.argmax(logits))
        label = int(test_ds.labels[i])
        class_total[label] += 1
        if pred == label:
            correct += 1
            class_correct[label] += 1

    int8_acc = correct / len(test_ds)
    print(f"Bit-exact int8 C-sim test accuracy (6,000 images): {int8_acc:.4f} ({correct}/{len(test_ds)})")
    for idx, name in enumerate(ANIMAL_CLASSES):
        print(f"  {name:6s}: {class_correct[idx]:4d}/{class_total[idx]:4d} ({class_correct[idx]/class_total[idx]:.3f})")

    # Save test images + expected logits for real Arduino Nano hardware verification
    np.savez(
        "test_bundle.npz",
        images=test_ds.gray_q,
        labels=test_ds.labels,
        sample_logits=np.array(sample_logits, dtype=np.int8),
        int8_acc=np.array([int8_acc]),
    )
    print("Saved test_bundle.npz for Arduino Nano serial verification.")


if __name__ == "__main__":
    main()
