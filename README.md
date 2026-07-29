# Smart Fridge — Autonomous Inventory Tracking System

> **Final Project — Embedded Systems & Computer Vision**  
> **Authors:** Oren Nizry  
> **Platform:** Raspberry Pi 5 · Picamera2 (CSI) · HX711 Load Cell · YOLOv8 + MobileNetV3 Metric Learning

---

## Table of Contents

- [Overview](#overview)
- [System Architecture](#system-architecture)
- [Hardware & Electronic Connections](#hardware--electronic-connections)
- [Communication Protocols](#communication-protocols)
- [The Two-Stage Vision Model (Deep Dive)](#the-two-stage-vision-model-deep-dive)
  - [Stage 1 — YOLOv8 Product Detector](#stage-1--yolov8-product-detector)
  - [Stage 2 — FridgeEmbedder (Metric Learning)](#stage-2--fridgeembedder-metric-learning)
  - [AdaFace Loss Function](#adaface-loss-function)
  - [Three-Zone Decision System](#three-zone-decision-system)
  - [Open-Set Recognition vs Classical Classification](#open-set-recognition-vs-classical-classification)
- [Finite State Machine (FSM)](#finite-state-machine-fsm)
- [Module Overview](#module-overview)
- [Training Notebook](#training-notebook)
- [Supporting Scripts](#supporting-scripts)
  - [Weight Calibration (check\_weight.py)](#weight-calibration-check_weightpy)
  - [Dataset Collection (taking\_images.py)](#dataset-collection-taking_imagespy)
- [3D Printed Enclosure (STL Files)](#3d-printed-enclosure-stl-files)
- [Web Dashboard](#web-dashboard)
- [Performance Results](#performance-results)
- [Project Structure](#project-structure)
- [Setup & Running](#setup--running)

---

## Overview

**Smart Fridge** is a retrofit embedded system that converts any standard refrigerator into an autonomous inventory tracker. It requires **no hardware modifications** to the fridge itself — all components attach magnetically or via adhesive to the door frame and shelves.

The system fuses two sensing modalities:

| Sensor | What it measures | Why both are needed |
|---|---|---|
| **Camera (CSI)** | What product is moving | Cannot measure quantity of opaque containers |
| **Load cell (HX711)** | How much weight changed | Cannot identify which product caused the change |

Together they track: **which product** was added/removed and **how much of it remains**, displayed in real-time on a web dashboard accessible from any device on the local network.

**Key innovation:** Instead of classical N-class classification (which requires retraining to add new products), the system uses **Metric Learning** — each product is represented as a centroid on a unit hypersphere. A new product can be registered at runtime by placing it in front of the camera; the system stores its embedding without any retraining.

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                     Raspberry Pi 5                                  │
│                                                                     │
│  ┌─────────────┐   GPIO interrupt   ┌──────────────────────────┐   │
│  │  Door Reed  │ ─────────────────► │       main.py            │   │
│  │  Switch     │   BCM GPIO 22       │   FSM Orchestrator       │   │
│  └─────────────┘                    │   (IDLE/PENDING_DET/      │   │
│                                     │    PENDING_W)             │   │
│  ┌─────────────┐   Bit-bang SPI     │         │                 │   │
│  │   HX711     │ ─────────────────► │   weight.py              │   │
│  │  Load Cell  │   BCM DT=17        │   24-bit ADC driver       │   │
│  │  24-bit ADC │   BCK SCK=27       │                           │   │
│  └─────────────┘                    │         │                 │   │
│                                     │         ▼                 │   │
│  ┌─────────────┐   CSI-2 ribbon     │   detection.py           │   │
│  │  Camera V2  │ ─────────────────► │   YOLO → ONNX Embedder   │   │
│  │  NoIR       │   (Picamera2)      │   Cosine Nearest-Centroid │   │
│  └─────────────┘                    │         │                 │   │
│                                     │         ▼                 │   │
│                                     │   inventory.py           │   │
│                                     │   JSON CRUD layer         │   │
│                                     └──────────────────────────┘   │
│                                               │                     │
│                                     ┌─────────▼──────────┐         │
│                                     │    web_app.py       │         │
│                                     │  Flask REST API     │         │
│                                     │  Port :5002         │         │
│                                     └─────────────────────┘         │
│                                     ┌─────────────────────┐         │
│                                     │  MJPEG Stream       │         │
│                                     │  Port :5001         │         │
│                                     └─────────────────────┘         │
└─────────────────────────────────────────────────────────────────────┘
              │                              ▲
              │ Wi-Fi LAN                    │ HTTP polling
              ▼                              │
      ┌───────────────┐              ┌───────────────┐
      │  Web Browser  │◄─────────────│  Dashboard    │
      │  (any device) │              │  index.html   │
      └───────────────┘              └───────────────┘
```

---

## Hardware & Electronic Connections

### Components

| Component | Model | Interface | Purpose |
|---|---|---|---|
| Main board | Raspberry Pi 5 (8 GB) | — | Central processing |
| Camera | Pi Camera Module V2 NoIR | CSI-2 (ribbon cable) | Product detection |
| Load cell amplifier | HX711 24-bit ADC | Bit-bang SPI (GPIO) | Weight measurement |
| Load cell | 5 kg strain gauge | Analog (to HX711) | Weighing the shelf |
| Door sensor | Magnetic reed switch (NC) | GPIO interrupt | Detect door open/close |
| Enclosure | Custom 3D-printed (PLA) | — | Mounts camera + Pi to door |

### GPIO Pinout (BCM numbering)

```
Raspberry Pi 5 GPIO Header
──────────────────────────────────────────────────────────────
Pin  BCM  Signal        Connected To            Direction
──────────────────────────────────────────────────────────────
 11   17  HX711_DT      HX711 DATA (DOUT)       INPUT  (pull-up)
 13   27  HX711_SCK     HX711 CLOCK (PD_SCK)    OUTPUT
 15   22  DOOR_SENSOR   Reed switch → GND        INPUT  (pull-up)
──────────────────────────────────────────────────────────────
  2    —  5V Power      HX711 VCC, Camera VCC   POWER
  6    —  GND           HX711 GND, Switch GND   GROUND
```

### HX711 Wiring Diagram

```
HX711 Module              Raspberry Pi 5
────────────────          ──────────────────
   VCC ──────────────────── Pin 2  (5V)
   GND ──────────────────── Pin 6  (GND)
   DT  ──────────────────── Pin 11 (GPIO 17, BCM)
   SCK ──────────────────── Pin 13 (GPIO 27, BCM)
   E+  ──────┐
   E-  ──────┤  Load Cell (5 kg strain gauge)
   A+  ──────┤  (full Wheatstone bridge)
   A-  ──────┘
```

### Door Reed Switch Wiring

```
Reed Switch (Normally Closed)
────────────────────────────
   Terminal 1 ── Pin 15 (GPIO 22, BCM)
   Terminal 2 ── Pin 6  (GND)

Pull-up: GPIO.setup(22, GPIO.IN, pull_up_down=GPIO.PUD_UP)
Logic: GPIO.HIGH = door open, GPIO.LOW = door closed
```

---

## Communication Protocols

### 1. HX711 — Bit-Bang SPI (Custom 24-bit Protocol)

The HX711 does **not** use standard SPI — it has a proprietary synchronous serial protocol driven entirely by software bit-banging on BCM GPIO 17 (DT/DOUT) and GPIO 27 (SCK/PD_SCK).

**Read cycle:**

```
1. Wait for DOUT to go LOW  → sensor indicates data is ready
2. Clock in 24 data bits:
      for bit in range(24):
          SCK = HIGH        → rising edge latches next bit
          read DT pin       → MSB first
          SCK = LOW
3. Send 1 gain pulse (25th SCK pulse) → selects Channel A, Gain 128 for next read
4. Convert to signed 24-bit (two's complement):
      if raw & 0x800000:
          raw -= 0x1000000
```

**Clock timing:** No hardware SPI clock — each pulse is a direct `GPIO.output()` call. At 50 MHz system clock, one read takes ~5–10 ms.

**Calibration formula:**

$$\text{weight\_g} = \frac{\text{raw\_ADC} - \text{zero\_offset}}{\text{CALIBRATION\_FACTOR}}$$

Where `CALIBRATION_FACTOR = 342.4` units/gram (determined by the `run_calibration()` interactive procedure in `weight.py`).

**Anti-drift:** Readings between 0.5 g and `DRIFT_THRESHOLD = 2.0 g` are automatically re-tared to eliminate sensor drift at rest.

---

### 2. CSI-2 — Camera Interface (Picamera2)

The Camera Module V2 NoIR connects via the **CSI-2 (Camera Serial Interface 2)** ribbon cable to the Pi's dedicated MIPI CSI port. Data is not routed through GPIO — it flows directly into the Pi's ISP (Image Signal Processor).

**Configuration:**

```python
picam2 = Picamera2()
cfg = picam2.create_preview_configuration(
    main={"size": (640, 480), "format": "RGB888"}
)
picam2.configure(cfg)
picam2.start()
frame = picam2.capture_array()  # returns numpy array, RGB order
```

**Key detail:** Picamera2 returns frames in **RGB888** format (not BGR). This is important because:
- OpenCV functions expect BGR → `cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)` required before `cv2.imwrite()`
- The ONNX embedder was trained on RGB → **no conversion** before passing to the model

---

### 3. GPIO Interrupt — Door Sensor

The magnetic reed switch triggers a hardware interrupt on **BCM GPIO 22** using RPi.GPIO's event detection:

```python
GPIO.setup(DOOR_PIN, GPIO.IN, pull_up_down=GPIO.PUD_UP)
GPIO.add_event_detect(DOOR_PIN, GPIO.BOTH, callback=_door_cb, bouncetime=400)
```

- `GPIO.BOTH` — fires on both rising (door open) and falling (door close) edges
- `bouncetime=400` ms — hardware debounce to prevent spurious triggers from magnet vibration
- The callback runs in a **separate thread** created by RPi.GPIO's event system

**Door logic:**
```
GPIO.HIGH (pull-up, magnet removed)  →  DOOR OPENED  →  initialize hardware
GPIO.LOW  (magnet present, NC switch) →  DOOR CLOSED  →  shutdown hardware, restart process
```

---

### 4. MJPEG Streaming — Live Video Feed

A Flask micro-server streams the annotated camera feed over HTTP on port **5001** using the **MJPEG (Motion JPEG)** format:

```
Content-Type: multipart/x-mixed-replace; boundary=frame

Each frame:
  --frame\r\n
  Content-Type: image/jpeg\r\n
  \r\n
  <JPEG bytes>\r\n
```

YOLO bounding-box annotations are drawn on each frame before encoding. The stream is accessible at `http://raspberrypi.local:5001/video_feed` from any browser on the LAN.

**Thread safety:** `_cam_lock` (a `threading.Lock`) protects all `_picam2.capture_array()` calls since the stream server and the detection pipeline both access the camera from different threads.

---

### 5. REST API — Flask Dashboard Backend

`web_app.py` runs as a **subprocess** (launched by `main.py`) on port **5002**, providing a JSON REST API for the web dashboard:

| Endpoint | Method | Description |
|---|---|---|
| `GET /api/inventory` | GET | Full inventory with weights and percentages |
| `GET /api/status` | GET | System status, uptime, last door event |
| `GET /api/pending_new_product` | GET | Checks if `pending_product.json` exists (polled every 5s by frontend) |
| `POST /api/add_product` | POST | Registers a new product name for a pending unknown embedding |
| `POST /api/rename_product` | POST | Renames an `unknown_product_N` entry |
| `POST /api/remove_item` | POST | Manually removes an item by ID |
| `GET /api/log` | GET | Parsed log events (ADD/REMOVE/DOOR/ERROR) |

All responses are **JSON**. All file writes use **atomic replacement** (`os.replace()`) — a single `rename(2)` syscall on Linux that prevents partial writes on crash:

```python
def _save_json(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)   # atomic on Linux
```

---

### 6. File-Based IPC — Module Communication

`detection.py` and `inventory.py` communicate asynchronously via two flag files instead of direct function calls (to avoid circular imports and blocking):

| File | Written by | Read by | Purpose |
|---|---|---|---|
| `models/reload_gallery.flag` | `inventory.py` | `detection.py` (checked every frame) | Triggers hot-reload of `gallery_init.json` after a new product is registered |
| `pending_product.json` | `main.py` | `web_app.py` (polled every 5s) | Signals the dashboard that an unknown product needs a name |

---

## The Two-Stage Vision Model (Deep Dive)

The vision pipeline is the core engineering contribution of this project. Classical N-class softmax classifiers require full retraining every time a new product is added. This system solves that with **open-set metric learning** — products live as geometric points on a 512-dimensional unit hypersphere.

```
Camera Frame (640×480 RGB)
        │
        ▼
┌───────────────────────────────────┐
│  STAGE 1: YOLOv8 (NCNN format)   │  ~8-12 FPS on Pi 5
│  Product detection + bounding box │
│  CONF threshold = 0.82            │
│  All class names remapped → "product" │
└───────────────┬───────────────────┘
                │ Crop + 10% padding + letterbox → 224×224 RGB
                ▼
┌───────────────────────────────────┐
│  STAGE 2: FridgeEmbedder (ONNX)  │
│  MobileNetV3-Large backbone       │
│  85% frozen (ImageNet weights)    │
│  512-d embedding head             │
│  L2-normalized → unit vector      │
└───────────────┬───────────────────┘
                │ cosine distance to all centroids
                ▼
┌───────────────────────────────────┐
│  NEAREST-CENTROID DECISION        │
│  dist < T_match  → KNOWN (0.4922) │
│  dist < T_noise  → NOVEL (1.0511) │
│  dist > T_noise  → NOISE          │
└───────────────────────────────────┘
```

### Stage 1 — YOLOv8 Product Detector

- **Format:** Converted to **NCNN** (Tencent's mobile inference framework) for optimal Raspberry Pi 5 performance
- **Model files:** `best_ncnn_model/best.ncnn.bin` + `best.ncnn.param`
- **Purpose:** Localize **where** a product is in the frame, crop it, and pass it to Stage 2. The YOLO model does **not** identify the product type — all detected classes are renamed to `"product"` at load time:
  ```python
  for key in list(model.names.keys()):
      model.names[key] = "product"
  ```
- **Preprocessing pipeline:**
  ```
  Raw frame → YOLO detect → best bounding box (highest confidence)
           → expand by +10% on each side (safety margin)
           → letterbox-pad to square → resize to 224×224 RGB
           → ImageNet normalize (mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
           → (1,3,224,224) float32 tensor → ONNX embedder
  ```

---

### Stage 2 — FridgeEmbedder (Metric Learning)

**Architecture: MobileNetV3-Large + 512-d Embedding Head**

```python
class FridgeEmbedder(nn.Module):
    def __init__(self, embed_dim=512):
        # MobileNetV3-Large backbone (ImageNet pretrained)
        # First 85% of parameters FROZEN
        # Classifier head replaced with:
        #   AdaptiveAvgPool2d → Linear(960, 512) → Hardswish → Dropout(0.2)
        #                     → Linear(512, embed_dim)
        # Output: raw (un-normalized) 512-d embedding
```

- **Why MobileNetV3?** Designed for edge inference — efficient depthwise separable convolutions with Squeeze-and-Excite blocks. Runs in ONNX format directly on Pi CPU.
- **Why 85% frozen?** ImageNet weights already encode strong low-level features (edges, textures). Only the upper layers are fine-tuned to adapt to fridge-specific appearance.
- **Output format:** Raw embeddings are returned (not L2-normalized). The AdaFace loss normalizes internally to use the norm as a quality signal. At inference, the ONNX model wraps the embedder with an explicit `F.normalize(embedding, p=2, dim=1)` so all exported vectors are unit-length.

**Centroids and the Gallery (`gallery_init.json`)**

After training, class centroids are computed from all training embeddings:

$$\mu_c = \frac{1}{n_c} \sum_{i=1}^{n_c} f(x_i), \quad \hat{\mu}_c = \frac{\mu_c}{\|\mu_c\|}$$

The gallery JSON ships to the Pi with:
```json
{
  "centroids": {
    "milk":    [0.032, -0.041, ...],   // 512-d L2-normalized vector
    "cottage": [...],
    "ketchup": [...],
    "eggs":    [...]
  },
  "T_match": 0.4922,
  "T_noise": 1.0511
}
```

At runtime, `reload_gallery()` hot-reloads this file whenever a new product is registered — **no process restart needed**.

---

### AdaFace Loss Function

Standard ArcFace treats all training samples equally regardless of image quality. **AdaFace** (Kim et al., CVPR 2022) adapts the angular margin based on the embedding norm — a proxy for image quality:

$$L = -\frac{1}{N} \sum_{i=1}^N \log \frac{e^{s \cdot (\cos\theta_{y_i} - m_i)}}{e^{s \cdot (\cos\theta_{y_i} - m_i)} + \sum_{j \neq y_i} e^{s \cdot \cos\theta_j}}$$

Where the adaptive margin $m_i$ scales with embedding norm:

$$m_i = m + h \cdot \left(\hat{z}_i - \text{median}(z)\right), \quad \hat{z}_i = \text{normalized norm}$$

| Embedding norm | Quality interpretation | Margin applied |
|---|---|---|
| **High** | Confident, clear image | **Large** margin (harder optimization target) |
| **Low** | Blurry, occluded image | **Small/negative** margin (gentler target) |

**Hyperparameters used:** `m=0.4, h=0.333, s=16.0, t_alpha=0.05`

This produces tighter, better-separated clusters than standard cross-entropy or ArcFace, which is critical for the threshold-based decision system.

---

### Three-Zone Decision System

Cosine distance $d(f, \mu_c)$ to the nearest centroid determines the output:

```
Cosine Distance
0.0          T_match=0.492          T_noise=1.051          2.0
 │──────────────────│──────────────────────│──────────────│
 │   KNOWN ZONE     │   INNOVATION ZONE    │  NOISE ZONE  │
 │  (matched product)│  (new product)       │ (background) │
 │  → STATUS_EXISTING│  → STATUS_NEW        │→ STATUS_NOISE│
```

**Why T_noise >> T_match matters:**
- The gap `[T_match, T_noise]` creates an "innovation zone" that acts as a safe buffer
- Any product visually similar to existing ones will still fall below T_noise
- Only true background noise (empty shelf, hand, light glare) exceeds T_noise
- Centroid-to-centroid distances in the trained gallery: **1.168 – 1.275** — all well above T_noise, guaranteeing zero false positives between known classes

**Threshold derivation (from training data only, never val/test):**
```python
T_match = np.percentile(intra_class_distances, 95)   # 95th percentile of within-class distances
T_noise = inter_class_centroid_distance.min()         # minimum between-class separation
```

---

### Open-Set Recognition vs Classical Classification

| | Classical Softmax | This System (Metric Learning) |
|---|---|---|
| Adding new product | Full retraining required | Register centroid at runtime |
| Unknown product | Forced into wrong class | Flagged as NOVEL |
| Confidence measure | Softmax probability (not reliable) | Cosine distance (geometric, reliable) |
| Generalization | Fixed N classes | Open-set, dynamic gallery |
| On-device update | Not possible | `reload_gallery.flag` triggers hot-reload |

---

## Finite State Machine (FSM)

`main.py` implements a lightweight FSM with 3 states per scan tick (300 ms interval):

```
                    ┌──────────────────────────────────────┐
                    │             DOOR OPEN                │
                    │         _init_hardware()             │
                    │   (tare scale, start camera, YOLO    │
                    │    warm-up, start MJPEG stream)       │
                    └─────────────┬────────────────────────┘
                                  │
                            ┌─────▼──────┐
                  ┌──────── │    IDLE    │ ◄──────────────────────────┐
                  │  weight  └─────┬──────┘  timeout / fire complete   │
                  │  DROP > 15g    │ new label                          │
                  │                │ appears                            │
                  ▼                ▼                                    │
         ┌──────────────┐  ┌──────────────┐                            │
         │ PENDING_DET  │  │  PENDING_W   │                            │
         │              │  │              │                             │
         │ weight fell, │  │ label seen,  │                             │
         │ waiting for  │  │ waiting for  │                             │
         │ camera to    │  │ weight to    │                             │
         │ ID the item  │  │ confirm add  │                             │
         └──────┬───────┘  └──────┬───────┘                            │
                │                 │                                     │
          camera         weight > 15g                                   │
          confirms                │                                     │
          label                   └─────────────────────────────────────┘
                │                       inventory.add_item() / auto_register
                └────────────────────►  inventory.remove_by_id()
                                        _ev.baseline updated
```

**Key design decisions:**
- `_ev.baseline` tracks cumulative weight offset (not absolute weight) — prevents drift across multiple add/remove events in one door-open session
- `STABLE_READINGS = 3` consecutive weight samples within `STABLE_MAX_VARIANCE_G = 10g` required before acting on a weight delta
- `EVENT_TIMEOUT_SEC = 15s` — if the FSM is stuck in PENDING state (e.g., object moved out of frame), it times out and returns to IDLE
- On door close: `os.execv()` restarts the entire process for a clean state — avoids memory leaks and stale camera handles across sessions

---

## Module Overview

| File | Role | Key functions |
|---|---|---|
| [`main.py`](embedded_project_final/main.py) | FSM orchestrator, GPIO setup, session management | `_door_cb()`, `_scan_tick()`, `_scan_loop()`, `_init_hardware()`, `_shutdown_hardware()` |
| [`detection.py`](embedded_project_final/detection.py) | Two-stage vision pipeline (YOLO + ONNX + centroid search) + MJPEG stream | `get_current_detections()`, `reload_gallery()`, `preprocess_crop()`, `start_stream_server()` |
| [`inventory.py`](embedded_project_final/inventory.py) | JSON-based inventory CRUD + unknown product registration | `add_item()`, `remove_by_id()`, `auto_register_unknown_product()`, `rename_product()` |
| [`weight.py`](embedded_project_final/weight.py) | HX711 bit-bang driver + interactive calibration | `tare()`, `get_weight_grams()`, `run_calibration()`, `_read_raw()` |
| [`web_app.py`](embedded_project_final/web_app.py) | Flask REST API + dashboard backend | `api_inventory()`, `api_status()`, `api_add_product()`, `_parse_log_line()` |

**Inter-module dependencies:**
```
main.py
  ├── imports: detection, inventory, weight
  └── spawns:  web_app.py (subprocess)

web_app.py
  └── imports: inventory

detection.py ←─── reload_gallery.flag ───► inventory.py
                   pending_product.json
```

---

## Training Notebook

[`embedding_training_notebook.ipynb`](embedding_training_notebook.ipynb) — Google Colab notebook for training `FridgeEmbedder` from scratch.

### Notebook Sections

| Section | Description |
|---|---|
| **0. Imports** | PyTorch, timm, ultralytics, scikit-learn, GradCAM |
| **1. Data inspection** | Mount Google Drive, count raw images per class |
| **2. YOLO crop pipeline** | `expand_bbox()`, `letterbox_square()`, visual pipeline check per class |
| **3. Crop dataset generation** | Run all raw images through YOLO, save 224×224 crops; background false-detection rate check |
| **4. Augmentations + model** | `ColorJitter`, `RandomPerspective`, `RandomRotation`, `RandomResizedCrop`, `RandomHorizontalFlip`, `RandomGrayscale`, `GaussianBlur` |
| **5. AdaFace training** | `FridgeEmbedder` + `AdaFaceLoss`, AdamW, ReduceLROnPlateau, early stopping (patience=10) |
| **6. Post-training analysis** | Loss/accuracy/LR curves, intra/inter-class distance histograms, centroid derivation |
| **7. Explainability** | GradCAM heatmaps showing which image regions drive the embedding (via linear probe) |
| **8. Test evaluation** | Cosine nearest-centroid on held-out test set; confusion matrix; zone distribution |
| **9. ONNX export** | `NormalizedEmbedder` wrapper → `fridge_embedder.onnx`; PyTorch vs ONNX numerical parity check; `gallery_init.json` saved |

### Training Configuration

```python
model_name  = 'mobilenet_v3_large'  # ImageNet V2 pretrained
embed_dim   = 512
freeze_pct  = 0.85                  # first 85% of params frozen
optimizer   = AdamW(lr=1e-4, weight_decay=1e-2)
scheduler   = ReduceLROnPlateau(factor=0.5, patience=3)
epochs      = (up to) 50  # early stopping patience=10
batch_size  = 64

# AdaFace hyperparameters
m       = 0.4     # base margin
h       = 0.333   # adaptive scale
s       = 16.0    # logit scale
t_alpha = 0.05    # EMA factor for running norm statistics
```

### Data Split

```
Total dataset: ~970 images across 4 classes (cottage, eggs, ketchup, milk)
  → 70 % train
  → 15 % validation
  → 15 % test

Centroids + thresholds derived from TRAIN ONLY.
Test set never touches threshold computation.
```

---

## Supporting Scripts

### Weight Calibration (`check_weight.py`)

A hardware connection test and raw ADC monitor. Run this **first** to verify the HX711 is wired correctly:

```bash
python check_weight.py
```

Output: continuous raw ADC values at 0.3s intervals. A working sensor shows large, stable numbers (e.g., `Raw ADC Value: 212847`). If you see `None` or constant 0, check VCC/GND wiring.

**Note:** This script uses different pins (DT=14, SCK=15) from the main system (DT=17, SCK=27). Update `DT_PIN` / `SCK_PIN` to match your wiring.

---

For full scale calibration, use the interactive `run_calibration()` mode in `weight.py`:

```bash
# On the Pi
cd ~/embedded_project
source ~/pi-env/bin/activate
python -c "import weight; weight.initialize(); weight.run_calibration()"
```

**Step-by-step procedure:**

```
Step 1: Remove ALL weight from the scale platform
        → Press ENTER
        → Script averages 20 readings for zero offset

Step 2: Enter the known calibration weight in grams
        (e.g., a 200g reference weight)

Step 3: Place the calibration weight on the platform
        → Press ENTER
        → Script reads 20 samples, computes factor

Output:
  Raw reading  : 274832.0
  Zero offset  : 206141.0
  Net raw      : 68691.0
  Known weight : 200.0 g
  ──────────────────────────────
  CALIBRATION_FACTOR = 343.455
  → Copy this into weight.py
```

**Live scale mode** (normal weighing, with auto-drift correction):
```bash
python -c "import weight; weight.initialize(); weight.run_scale()"
```

---

### Dataset Collection (`taking_images.py`)

Captures a labelled image dataset from the Pi camera for training a new product class.

```bash
# On the Pi — set the product name first
PRODUCT_NAME = "orange_juice"   # edit at top of script
python taking_images.py
```

- Opens a live MJPEG preview at `http://127.0.0.1:5000`
- Press **SPACE** in the terminal to capture and save a frame
- Press **Q** to quit
- Images saved to `/home/pi/dataset/<PRODUCT_NAME>/` as `<name>_000.jpg`, `_001.jpg`, ...
- Aim for **250+ images** per class, varying angle, distance, and lighting

---

## 3D Printed Enclosure (STL Files)

All enclosure parts are in [`stl_3d/`](stl_3d/). Print in **PLA or PETG** at 15–20% infill.

| File | Description | Notes |
|---|---|---|
| [`4.stl`](stl_3d/4.stl) | Main camera housing body | Mounts to fridge door frame via adhesive pad |
| [`assambly 1.stl`](stl_3d/assambly%201.stl) | Camera bracket assembly — first part | Adjustable tilt angle for camera |
| [`Assembly 2.stl`](stl_3d/Assembly%202.stl) | Camera bracket assembly — second part | Clips to main body |
| [`camera_stick (7).stl`](stl_3d/camera_stick%20(7).stl) | Camera mount extension arm | Positions camera ~15 cm above the shelf |

**Assembly order:**
1. Print all four parts
2. Insert Camera Module V2 into the camera housing (`4.stl`)
3. Thread CSI ribbon cable through the arm (`camera_stick`)
4. Attach bracket assemblies (`assambly 1` + `Assembly 2`) at the desired angle
5. Attach to fridge door interior wall — magnetic strip or 3M adhesive

---

## Web Dashboard

The dashboard (`embedded_project_final/templates/index.html`) is a single-page app served by Flask, with four tabs:

| Tab | Content |
|---|---|
| **Inventory** | Product cards with visual progress bar (current weight / initial weight), auto-generated shopping list for items below alert threshold |
| **Camera** | System status (uptime, last door event), live MJPEG stream from the fridge camera |
| **Controls** | Add/rename/remove products, set alert thresholds, banner alert when an unknown product is pending registration |
| **Log** | Color-coded event log (ADD=green, REMOVE=orange, DOOR=blue, ERROR=red), filtered from `fridge.log` |

Access from any device on the same Wi-Fi: `http://raspberrypi.local:5002`

---

## Performance Results

### FridgeEmbedder Training Results

| Metric | Value |
|---|---|
| Test Accuracy (Cosine Nearest-Centroid) | **100.0%** |
| Validation Accuracy | **100.0%** |
| Silhouette Score | **0.7759** (> 0.5 = well-separated clusters) |
| Davies-Bouldin Score | **0.7190** (< 1.0 = compact clusters) |
| T_match (p95 intra-class distance) | **0.4922** |
| T_noise (min inter-class centroid distance) | **1.0511** |
| ONNX vs PyTorch max absolute difference | **2.74 × 10⁻⁷** |
| Test zone distribution | 96.9% Known · 3.1% Innovation · 0% Noise |

All centroid-to-centroid distances: **1.168 – 1.275** — all above T_noise, guaranteeing zero cross-class false positives.

### Edge Runtime Performance (Raspberry Pi 5)

| Component | Performance |
|---|---|
| YOLOv8 + ONNX Embedder (combined) | **8–12 FPS** |
| Weight measurement latency | < 100 ms (5 samples × ~10 ms) |
| Weight accuracy at rest | ±2–3 g standard deviation |
| Minimum detectable weight change | **15 g** (configurable via `WEIGHT_CHANGE_THRESHOLD_G`) |
| Dashboard polling latency | < 2 s |

---

## Project Structure

```
Smart_Fridge/
│
├── embedded_project_final/          # ← MAIN SYSTEM (deploy to Pi)
│   ├── main.py                      # FSM orchestrator + door interrupt handler
│   ├── detection.py                 # YOLOv8 + ONNX FridgeEmbedder pipeline
│   ├── inventory.py                 # JSON inventory CRUD
│   ├── weight.py                    # HX711 24-bit ADC driver + calibration
│   ├── web_app.py                   # Flask REST API + dashboard server
│   ├── products.json                # Product registry (name, alert threshold)
│   ├── inventory.json               # Live inventory state
│   ├── thresholds.json              # Per-product alert thresholds
│   ├── best.pt                      # YOLOv8 PyTorch weights (inference fallback)
│   ├── best_ncnn_model/
│   │   ├── best.ncnn.bin            # YOLOv8 NCNN weights (used on Pi)
│   │   └── best.ncnn.param          # NCNN model definition
│   ├── models/
│   │   ├── best_model.pt            # FridgeEmbedder PyTorch checkpoint
│   │   ├── fridge_embedder.onnx     # FridgeEmbedder exported to ONNX
│   │   ├── fridge_embedder.onnx.data# Large ONNX external data file
│   │   └── gallery_init.json        # Centroids + T_match + T_noise
│   └── templates/
│       └── index.html               # Web dashboard (4-tab SPA)
│
├── fridge_project_classification_only/  # Baseline: pure classification approach
│   ├── main.py                          # Same FSM without metric learning
│   ├── detection.py                     # YOLO + softmax classification only
│   ├── inventory.py
│   ├── weight.py
│   └── web_app.py
│
├── raw_data/                        # Training dataset (images + YOLO labels)
│   ├── images/                      # ~970 JPEG images across 4 classes
│   │   ├── cottage_*.jpg
│   │   ├── eggs_*.jpg
│   │   ├── ketchup_*.jpg
│   │   └── milk_*.jpg
│   └── labels/                      # YOLO format .txt annotations
│
├── stl_3d/                          # 3D printable enclosure parts
│   ├── 4.stl                        # Main camera housing
│   ├── assambly 1.stl               # Bracket part 1
│   ├── Assembly 2.stl               # Bracket part 2
│   └── camera_stick (7).stl         # Camera extension arm
│
├── embedding_training_notebook.ipynb # Google Colab training notebook (9 sections)
├── check_weight.py                   # HX711 hardware connection test
├── taking_images.py                  # Dataset capture tool (SPACE to snap)
├── requirements.txt                  # Pi runtime dependencies
│
├── ספר_פרוייקט_21.6.26.docx         # Full project book (Hebrew)
├── דוח_ביניים_מקרר_חכם.pdf          # Interim report (Hebrew)
└── מצגת סוף.pptx                    # Final presentation (Hebrew)
```

---

## Setup & Running

### Prerequisites

```bash
# On Raspberry Pi OS (64-bit, Bookworm)
sudo apt update
sudo apt install python3-picamera2 python3-pip libopencv-dev -y

cd ~/
git clone https://github.com/OrenNizry/Smart_Fridge.git
cd Smart_Fridge/embedded_project_final

python3 -m venv ~/pi-env --system-site-packages
source ~/pi-env/bin/activate
pip install -r ../requirements.txt
```

### Calibrate the Scale

```bash
python -c "import weight; weight.initialize(); weight.run_calibration()"
# Follow the interactive prompts and copy CALIBRATION_FACTOR into weight.py
```

### Collect Training Data for a New Product

```bash
# On Pi (before training)
python ../taking_images.py   # edit PRODUCT_NAME at top of script first
# Press SPACE to capture ~250 images, Q to quit
```

### Start the System

```bash
cd ~/Smart_Fridge/embedded_project_final
source ~/pi-env/bin/activate
python main.py
```

The system will:
1. Start the web dashboard at `http://raspberrypi.local:5002`
2. Wait for the door to open (GPIO interrupt)
3. On door open: initialize camera + scale, start MJPEG stream at `:5001/video_feed`, begin scan loop
4. On door close: save state, restart process

### Auto-Start on Boot

```bash
# /etc/systemd/system/smart_fridge.service
[Unit]
Description=Smart Fridge
After=network.target

[Service]
User=pi
WorkingDirectory=/home/pi/Smart_Fridge/embedded_project_final
ExecStart=/home/pi/pi-env/bin/python main.py
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl enable smart_fridge
sudo systemctl start smart_fridge
```
