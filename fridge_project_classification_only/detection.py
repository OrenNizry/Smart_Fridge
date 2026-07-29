"""
detection.py — Camera + YOLO inference
Class names and full weights loaded from products.json.
"""

import json
import logging
import socket
import threading
import time

import cv2
from flask import Flask, Response
from picamera2 import Picamera2
from ultralytics import YOLO
from werkzeug.serving import make_server

logger = logging.getLogger("detection")

# ── Config ─────────────────────────────────────────────────────────────────────
MODEL_PATH    = "/home/pi/fridge_project/best.pt"
PRODUCTS_PATH = "/home/pi/fridge_project/products.json"
STREAM_PORT   = 5001
CONFIDENCE    = 0.80

# ── Product registry ───────────────────────────────────────────────────────────
with open(PRODUCTS_PATH, "r") as f:
    _products = json.load(f)

# Order must match YOLO training class order (sorted alphabetically by Roboflow)
CLASS_NAMES: dict[int, str] = {i: name for i, name in enumerate(sorted(_products.keys()))}

def get_full_weight(label: str) -> float:
    return _products.get(label, {}).get("full_weight_g", 0.0)

# ── Model ──────────────────────────────────────────────────────────────────────
model = YOLO(MODEL_PATH, task="detect")

# ── Camera state ───────────────────────────────────────────────────────────────
_picam2   = None
_cam_lock = threading.Lock()

# ── Flask ──────────────────────────────────────────────────────────────────────
_app            = Flask(__name__)
_stream_started = False


# ── Camera lifecycle ───────────────────────────────────────────────────────────

def initialize_camera() -> None:
    global _picam2
    if _picam2 is not None:
        return
    _picam2 = Picamera2()
    cfg = _picam2.create_preview_configuration(
        main={"size": (640, 480), "format": "RGB888"}
    )
    _picam2.configure(cfg)
    _picam2.start()
    logger.info("Camera ready")


def shutdown_camera() -> None:
    global _picam2
    if _picam2 is None:
        return
    try:
        _picam2.stop()
        _picam2.close()
        logger.info("Camera closed successfully.")
    except Exception as e:
        logger.warning(f"Camera shutdown error (safe to ignore): {e}")
    _picam2 = None
    logger.debug("Camera released") 


# ── Detection ──────────────────────────────────────────────────────────────────

def get_current_detections() -> list[dict]:
    """
    Capture one frame and return detections immediately.
    Returns list of {"label": str, "confidence": float}.
    Returns [] if camera is not initialized.
    """
    if _picam2 is None:
        return []
    with _cam_lock:
        frame = _picam2.capture_array()
    results = model.predict(frame, conf=CONFIDENCE, verbose=False)
    detections = []
    for box in results[0].boxes:
        cls_id = int(box.cls[0])
        detections.append({
            "label":      CLASS_NAMES.get(cls_id, f"class{cls_id}"),
            "confidence": float(box.conf[0]),
        })
    return detections


# ── Stream ─────────────────────────────────────────────────────────────────────

def _generate_frames():
    """
    Infinite generator — re-reads _picam2 every frame.
    Never terminates — handles camera close/reopen between sessions.
    """
    while True:
        cam = _picam2
        if cam is None:
            time.sleep(0.1)
            continue
        try:
            with _cam_lock:
                frame = cam.capture_array()
            results   = model.predict(frame, conf=CONFIDENCE, verbose=False)
            annotated = results[0].plot()
            _, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                   + buf.tobytes() + b"\r\n")
        except Exception as e:
            logger.error(f"Stream frame error: {e}")
            time.sleep(0.1)


@_app.route("/")
def _index():
    return """<html>
    <head>
        <title>Smart Fridge</title>
        <style>
            body { font-family: Arial; text-align: center; background: #2c3e50; color: #fff; }
            img  { border: 4px solid #34495e; border-radius: 8px; max-width: 90%; }
        </style>
        <script>
            function reloadStream() {
                var img = document.getElementById('stream');
                img.src = '/video_feed?' + new Date().getTime();
            }
            // Auto-reconnect: check every 3s if stream is alive
            setInterval(function() {
                var img = document.getElementById('stream');
                if (!img.complete || img.naturalWidth === 0) {
                    reloadStream();
                }
            }, 3000);
        </script>
    </head>
    <body>
        <h2>Smart Fridge — Live View</h2>
        <img id="stream" src="/video_feed" onerror="setTimeout(reloadStream, 2000)">
        <p>YOLOv8 NCNN real-time detection</p>
    </body>
    </html>"""


@_app.route("/video_feed")
def _video_feed():
    return Response(
        _generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


def start_stream_server(port: int = STREAM_PORT) -> None:
    """
    Start Flask stream server once. Uses SO_REUSEADDR to avoid
    TIME_WAIT blocking port reuse after process restart.
    """
    global _stream_started
    if _stream_started:
        return

    # Bind socket manually with SO_REUSEADDR before Flask takes over
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("0.0.0.0", port))
    sock.listen(5)

    def _run():
        srv = make_server("0.0.0.0", port, _app, fd=sock.fileno())
        sock.close()
        logger.info(f"Stream server running on port {port}")
        srv.serve_forever()

    t = threading.Thread(target=_run, daemon=True, name="stream-server")
    t.start()
    _stream_started = True


# ── Standalone ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    initialize_camera()
    try:
        _app.run(host="0.0.0.0", port=STREAM_PORT, debug=False)
    finally:
        shutdown_camera()