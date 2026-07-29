"""
detection.py — Camera + YOLO inference + ONNX Embedding Matching
================================================================
"""

import json
import logging
import socket
import threading
import time
import os

import cv2
import numpy as np
import onnxruntime as ort
from flask import Flask, Response
from picamera2 import Picamera2
from ultralytics import YOLO
from werkzeug.serving import make_server, WSGIRequestHandler

# --- Silence Flask/Werkzeug HTTP request logs ---
logging.getLogger("werkzeug").setLevel(logging.ERROR)
class QuietHandler(WSGIRequestHandler):
    def log_request(self, code='-', size='-'):
        pass

logger = logging.getLogger("detection")

# ── Config ─────────────────────────────────────────────────────────────────────
YOLO_MODEL_PATH = "/home/pi/embedded_project/best_ncnn_model"
ONNX_MODEL_PATH = "/home/pi/embedded_project/models/fridge_embedder.onnx"
GALLERY_PATH    = "/home/pi/embedded_project/models/gallery_init.json"
RELOAD_FLAG     = "/home/pi/embedded_project/models/reload_gallery.flag"
STREAM_PORT     = 5001

# ── Globals for Metric Learning ────────────────────────────────────────────────
CENTROIDS = {}

# FIX #3: Initialize thresholds to infinity so that if gallery fails to load,
# all detections are classified as "noise" instead of silently passing through
# with distance 0.0 incorrectly matching everything.
T_MATCH   = float('inf')
T_NOISE   = float('inf')

# ── Throttle for detailed logging and image saving ─────────────────────────────
_last_log_time = 0.0
_last_log_state = ""
_last_crop_save_time = 0.0

def reload_gallery() -> None:
    global CENTROIDS, T_MATCH, T_NOISE
    try:
        with open(GALLERY_PATH, "r") as f:
            gallery_data = json.load(f)
        CENTROIDS = gallery_data["centroids"]
        T_MATCH   = gallery_data.get("T_match") or gallery_data.get("T_match_global")
        T_NOISE   = gallery_data.get("T_noise") or gallery_data.get("T_noise_global")
        if T_MATCH is None or T_NOISE is None:
            raise KeyError("Missing threshold keys in gallery_init.json")
        logger.info("Gallery loaded. T_match=%.4f T_noise=%.4f Items=%d",
                    T_MATCH, T_NOISE, len(CENTROIDS))
    except Exception as e:
        logger.error("Failed to load gallery: %s — T_MATCH/T_NOISE remain inf", e)

reload_gallery()

# ── Model Initialization ───────────────────────────────────────────────────────
logger.info("Loading YOLO model...")
model = YOLO(YOLO_MODEL_PATH, task="detect")

# Force YOLO to treat every detected class as 'product'
for key in list(model.names.keys()):
    model.names[key] = "product"

logger.info("Loading ONNX Embedder...")
ort_session = ort.InferenceSession(ONNX_MODEL_PATH)

# ── Camera state ───────────────────────────────────────────────────────────────
_picam2   = None
_cam_lock = threading.Lock()
_app            = Flask(__name__)
_stream_started = False

def initialize_camera() -> None:
    global _picam2
    if _picam2 is not None:
        return
    _picam2 = Picamera2()
    cfg = _picam2.create_preview_configuration(main={"size": (640, 480), "format": "RGB888"})
    _picam2.configure(cfg)
    _picam2.start()
    logger.info("Camera ready")

def shutdown_camera() -> None:
    """
    FIX #8: Acquire _cam_lock before setting _picam2 = None to prevent
    race condition with _generate_frames and get_current_detections
    which both read _picam2 inside the lock.
    """
    global _picam2
    with _cam_lock:
        if _picam2 is None:
            return
        try:
            _picam2.stop()
            _picam2.close()
            logger.info("Camera closed successfully.")
        except Exception:
            pass
        _picam2 = None

def preprocess_crop(crop_img: np.ndarray) -> np.ndarray:
    """
    Preprocess a crop for the ONNX embedder.
    Input is expected as RGB (Picamera2 native format).
    No color channel swap needed here — the model was trained on RGB.
    """
    img = cv2.resize(crop_img, (224, 224))
    # Input is already RGB from Picamera2 (format=RGB888), no cvtColor needed
    img = img.astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img = (img - mean) / std
    img = np.transpose(img, (2, 0, 1))
    img = np.expand_dims(img, axis=0)
    return img

# ── Detection status constants ─────────────────────────────────────────────────
STATUS_EXISTING     = "existing"
STATUS_NEW          = "new"
STATUS_NOISE        = "noise"
STATUS_NO_DETECTION = "no_detection"  # FIX #1: separate from noise

def get_current_detections() -> dict | None:
    """
    FIX #1: Returns a dict in ALL cases so the caller can distinguish between:
      - status='no_detection' : YOLO found nothing in the frame
      - status='noise'        : YOLO found something but embedding is too far from all centroids
      - status='existing'     : known product matched within T_match
      - status='new'          : unknown product between T_match and T_noise

    Returns None only on hard errors (camera not ready, empty crop).
    Full pipeline steps are logged to fridge.log on every state change
    or at most every 3 seconds for the same state.
    """
    global _last_log_time, _last_log_state, _last_crop_save_time

    if _picam2 is None:
        return None

    # Check and consume reload flag
    if os.path.exists(RELOAD_FLAG):
        reload_gallery()
        try:
            os.remove(RELOAD_FLAG)
        except OSError:
            pass

    with _cam_lock:
        frame = _picam2.capture_array()

    # ── Step 1: YOLO detection ─────────────────────────────────────────────────
    results = model.predict(frame, verbose=False)
    if not results or len(results[0].boxes) == 0:
        # No detection — silent return, no log spam
        return {
            "status": STATUS_NO_DETECTION,
            "label": None,
            "distance": None,
            "confidence": None,
            "embedding": None
        }

    boxes = results[0].boxes
    best_box   = max(boxes, key=lambda b: b.conf[0].item())
    confidence = float(best_box.conf[0].item())

    x1, y1, x2, y2 = map(int, best_box.xyxy[0])
    h, w = frame.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    crop = frame[y1:y2, x1:x2]

    if crop.size == 0:
        logger.warning("Step 1: YOLO box produced empty crop — skipping")
        return None

    # ── Step 2: ONNX embedding ─────────────────────────────────────────────────
    input_tensor = preprocess_crop(crop)
    
    # Save the exact input tensor image for validation (max once per 1.5 seconds)
    try:
        now = time.time()
        if (now - _last_crop_save_time) > 1.5:
            crops_dir = "/home/pi/embedded_project/crops"
            os.makedirs(crops_dir, exist_ok=True)
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            save_path = f"{crops_dir}/model_input_{timestamp}.jpg"
            
            # Revert tensor to image format (224, 224, 3)
            tensor_img = input_tensor[0].transpose(1, 2, 0)
            
            # Revert ImageNet normalization to get visible colors
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            tensor_img = (tensor_img * std) + mean
            
            # Clip values, convert to uint8, and swap RGB to BGR for OpenCV saving
            tensor_img = np.clip(tensor_img * 255.0, 0, 255).astype(np.uint8)
            tensor_bgr = cv2.cvtColor(tensor_img, cv2.COLOR_RGB2BGR)
            
            cv2.imwrite(save_path, tensor_bgr)
            _last_crop_save_time = now
    except Exception as e:
        logger.error(f"Failed to save tensor image: {e}")
        
    input_name   = ort_session.get_inputs()[0].name
    embedding    = ort_session.run(None, {input_name: input_tensor})[0][0]

    # ── Step 3: Nearest centroid search ───────────────────────────────────────
    min_dist   = float('inf')
    best_label = None

    for label, centroid in CENTROIDS.items():
        dist = np.linalg.norm(embedding - np.array(centroid))
        if dist < min_dist:
            min_dist   = dist
            best_label = label

    # ── Step 4: Threshold decision ────────────────────────────────────────────
    if min_dist <= T_MATCH:
        status      = STATUS_EXISTING
        final_label = best_label
    elif min_dist <= T_NOISE:
        status      = STATUS_NEW
        final_label = "unknown_product"
    else:
        status      = STATUS_NOISE
        final_label = "background_noise"

    # ── Logging — full pipeline steps, throttled per state ────────────────────
    _throttled_log(
        state_key=f"{status}_{final_label}",
        lines=[
            "--- Vision Pipeline Triggered ---",
            f"Step 1: YOLO detected 'product'  | conf={confidence:.2f} | box=({x1},{y1},{x2},{y2})",
            f"Step 2: Crop size={crop.shape[:2]}  | Embedding extracted via ONNX",
            f"Step 3: Nearest centroid='{best_label}'  | dist={min_dist:.4f}  | T_match={T_MATCH:.4f}  T_noise={T_NOISE:.4f}",
            f"Step 4: Decision -> [{status.upper()}]  | label={final_label}",
        ]
    )

    # Noise is now returned as a dict (not None) so main.py can log/react to it
    return {
        "status":     status,
        "label":      final_label,
        "distance":   float(min_dist),
        "confidence": confidence,
        "embedding":  embedding.tolist() if status != STATUS_NOISE else None
    }


def _throttled_log(state_key: str, lines: list[str]) -> None:
    """
    Log a block of lines only when state changes or >3 seconds have passed.
    Keeps the log readable without flooding it during stable states.
    """
    global _last_log_time, _last_log_state
    now = time.time()
    if state_key != _last_log_state or (now - _last_log_time) > 3.0:
        for line in lines:
            logger.info(line)
        _last_log_state = state_key
        _last_log_time  = now


def _generate_frames():
    while True:
        # FIX #8: read _picam2 reference safely
        with _cam_lock:
            cam = _picam2
        if cam is None:
            time.sleep(0.1)
            continue
        try:
            with _cam_lock:
                frame = cam.capture_array()
            results   = model.predict(frame, conf=0.5, verbose=False)
            annotated = results[0].plot()
            
            # Convert RGB (Picamera native) to BGR for correct OpenCV display on stream
            annotated = cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR)
            
            _, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n")
        except Exception:
            time.sleep(0.1)

@_app.route("/")
def _index():
    return ""

@_app.route("/video_feed")
def _video_feed():
    return Response(_generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")

def start_stream_server(port: int = STREAM_PORT) -> None:
    """
    FIX #8 (partial): wrap socket in try/finally so it is always closed
    if make_server raises, preventing fd leak.
    """
    global _stream_started
    if _stream_started:
        return

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("0.0.0.0", port))
    sock.listen(5)

    def _run():
        try:
            srv = make_server("0.0.0.0", port, _app, fd=sock.fileno(), request_handler=QuietHandler)
            logger.info("Stream server running on port %d", port)
            srv.serve_forever()
        finally:
            sock.close()

    threading.Thread(target=_run, daemon=True, name="stream-server").start()
    _stream_started = True

if __name__ == "__main__":
    initialize_camera()
    try:
        _app.run(host="0.0.0.0", port=STREAM_PORT, debug=False)
    finally:
        shutdown_camera()