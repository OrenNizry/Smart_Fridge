"""
main.py — Smart Fridge orchestrator
"""

import time
import threading
import logging
import os
import sys
import json
import numpy as np

import RPi.GPIO as GPIO
import weight
import detection
import inventory
import subprocess

# ── Config ─────────────────────────────────────────────────────────────────────
DOOR_PIN                  = 22
SCAN_INTERVAL_SEC         = 0.3
WEIGHT_CHANGE_THRESHOLD_G = 15.0
STABLE_READINGS           = 3
STABLE_MAX_VARIANCE_G     = 10.0
EVENT_TIMEOUT_SEC         = 15.0
PRODUCTS_PATH             = "/home/pi/embedded_project/products.json"
LOG_PATH                  = "/home/pi/embedded_project/fridge.log"
PENDING_PRODUCT_PATH      = "/home/pi/embedded_project/pending_product.json"

with open(PRODUCTS_PATH, "r") as f:
    PRODUCTS = json.load(f)

os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_PATH, encoding="utf-8"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("main")
logging.getLogger("picamera2").setLevel(logging.WARNING)
logging.getLogger("picamera2.picamera2").setLevel(logging.WARNING)

class _S:
    IDLE        = "IDLE"
    PENDING_DET = "PENDING_DET"
    PENDING_W   = "PENDING_W"

class Event:
    def __init__(self):
        self.state        = _S.IDLE
        self.weight_delta = 0.0
        self.label        = None
        self.top_det      = None
        self.started_at   = None
        self.baseline     = 0.0

    def open(self, state: str, **kw) -> None:
        self.state      = state
        self.started_at = time.time()
        for k, v in kw.items():
            setattr(self, k, v)
        logger.info("EVENT OPEN  [%s] %s", state, kw)

    def close(self, reason: str) -> None:
        logger.info("EVENT CLOSE [%s] → IDLE | %s", self.state, reason)
        self.state        = _S.IDLE
        self.weight_delta = 0.0
        self.label        = None
        self.top_det      = None
        self.started_at   = None

_ev             = Event()
_session_active = threading.Event()
_labels_last_scan: set[str] = set()

def _init_hardware() -> None:
    logger.info("--- DOOR OPEN: initializing hardware ---")
    try:
        detection.shutdown_camera()
    except Exception:
        pass

    weight.initialize()
    time.sleep(0.3)
    weight.tare()
    _ev.baseline = 0.0
    logger.info("Scale ready, baseline = 0g")

    detection.initialize_camera()
    detection.start_stream_server()

    logger.info("YOLO warm-up...")
    detection.model.predict(
        np.zeros((480, 640, 3), dtype=np.uint8), conf=0.9, verbose=False
    )
    logger.info("YOLO ready")

def _shutdown_hardware() -> None:
    logger.info("--- DOOR CLOSED: shutting down hardware ---")
    detection.shutdown_camera()
    weight.deactivate()
    logger.info("Restarting process for clean state...")
    GPIO.cleanup()
    os.execv(sys.executable, [sys.executable] + sys.argv)

def _stable_weight() -> float | None:
    """
    FIX #4: Replaced the misleading list-comprehension that abused
    'if not time.sleep(0.05)' (which worked by accident since sleep returns None).
    Now written as a plain loop for clarity and correctness.
    """
    readings = []
    for _ in range(STABLE_READINGS):
        r = weight.get_weight_grams(samples=1)
        if r is not None:
            readings.append(r)
        time.sleep(0.05)

    if not readings:
        return None
    if max(readings) - min(readings) > STABLE_MAX_VARIANCE_G:
        return None
    return sum(readings) / len(readings)

def _remove_closest(label: str, weight_g: float) -> str | None:
    db         = inventory.get_inventory()
    candidates = {k: v for k, v in db.items() if v["label"] == label}
    if not candidates:
        return None
    best_id = min(candidates, key=lambda k: abs(candidates[k]["current_weight_g"] - weight_g))
    inventory.remove_by_id(best_id)
    logger.info("REMOVED %s (%.0fg, target was %.0fg)",
                best_id, candidates[best_id]["current_weight_g"], weight_g)
    return best_id

def _check_timeout() -> None:
    if _ev.state == _S.IDLE:
        return
    elapsed = time.time() - _ev.started_at
    if elapsed < EVENT_TIMEOUT_SEC:
        return
    logger.warning("TIMEOUT [%s] after %.0fs | delta=%.0fg | label=%s",
                   _ev.state, elapsed, _ev.weight_delta, _ev.label)
    if _ev.state == _S.PENDING_DET:
        _ev.baseline += _ev.weight_delta
    _ev.close("timeout")

def _scan_loop() -> None:
    global _labels_last_scan
    logger.info("Scan loop started")
    time.sleep(1.5)

    # Snapshot existing items visible at door-open time
    try:
        det = detection.get_current_detections()
        if det and det["status"] == detection.STATUS_EXISTING:
            _labels_last_scan = {det["label"]}
        else:
            _labels_last_scan = set()
        logger.info("Existing items at door-open: %s", _labels_last_scan)
    except Exception:
        _labels_last_scan = set()

    while _session_active.is_set():
        try:
            _scan_tick()
        except Exception as e:
            logger.error("Scan tick crashed: %s", e)
        time.sleep(SCAN_INTERVAL_SEC)
    logger.info("Scan loop ended")

def _scan_tick() -> None:
    global _labels_last_scan
    _check_timeout()

    w     = _stable_weight()
    delta = (w - _ev.baseline) if w is not None else None

    try:
        det_raw = detection.get_current_detections()
    except Exception:
        det_raw = None

    if det_raw and det_raw["status"] in (detection.STATUS_EXISTING, detection.STATUS_NEW):
        det = det_raw
    else:
        if det_raw:
            logger.debug("Scan tick: ignoring detection status='%s'", det_raw["status"])
        det = None

    labels = {det["label"]} if det else set()
    top    = det

    if _ev.state == _S.IDLE:
        if delta is not None and delta < -WEIGHT_CHANGE_THRESHOLD_G:
            logger.info("TRIGGER: weight DROP %.0fg → waiting for camera", delta)
            _ev.open(_S.PENDING_DET, weight_delta=delta)

        elif delta is not None and delta > WEIGHT_CHANGE_THRESHOLD_G:
            actual_det = top if top else _ev.top_det
            if actual_det:
                if actual_det["status"] == detection.STATUS_EXISTING:
                    new_id = inventory.add_item(actual_det["label"], current_weight_g=delta)
                    _ev.baseline += delta
                    logger.info("ADDED %s (%s, %.0fg)", new_id, actual_det["label"], delta)
                elif actual_det["status"] == detection.STATUS_NEW:
                    new_label = inventory.auto_register_unknown_product(delta, actual_det["embedding"])
                    if new_label:
                        with open(PENDING_PRODUCT_PATH, "w") as f:
                            json.dump({"pending": True, "old_label": new_label}, f)
                        with open("/home/pi/embedded_project/models/reload_gallery.flag", "w") as f:
                            f.write("reload")
                        logger.info("NEW PRODUCT AUTO-REGISTERED: %s", new_label)
                    _ev.baseline += delta
            else:
                _ev.baseline += delta

        else:
            new_labels = labels - _labels_last_scan
            if new_labels:
                new_label = list(new_labels)[0]
                logger.info("TRIGGER: label '%s' appeared → waiting for weight", new_label)
                _ev.open(_S.PENDING_W, label=new_label, top_det=top)

    elif _ev.state == _S.PENDING_DET:
        if top:
            if top["status"] == detection.STATUS_EXISTING:
                removed = _remove_closest(top["label"], abs(_ev.weight_delta))
                _ev.baseline += _ev.weight_delta
                _ev.close(f"removed {removed}")
            elif top["status"] == detection.STATUS_NEW:
                _ev.baseline += _ev.weight_delta
                _ev.close("removed unknown item")

    elif _ev.state == _S.PENDING_W:
        if delta is not None and delta > WEIGHT_CHANGE_THRESHOLD_G:
            # המשקל התייצב - נותנים עדיפות למה שהמצלמה רואה עכשיו
            actual_det = top if top else _ev.top_det
            
            if actual_det and actual_det["status"] == detection.STATUS_NEW:
                new_label = inventory.auto_register_unknown_product(delta, actual_det["embedding"])
                if new_label:
                    with open(PENDING_PRODUCT_PATH, "w") as f:
                        json.dump({"pending": True, "old_label": new_label}, f)
                    with open("/home/pi/embedded_project/models/reload_gallery.flag", "w") as f:
                        f.write("reload")
                    logger.info("NEW PRODUCT AUTO-REGISTERED via PENDING_W: %s", new_label)
                _ev.baseline += delta
                _ev.close("added unknown product")
            else:
                label_to_add = actual_det["label"] if actual_det else _ev.label
                # מקרה קצה: איבדנו את התמונה ואין לנו Embedding לשמור
                if label_to_add == "unknown_product":
                    logger.warning("Lost visual of NEW product at weight time, cannot register without embedding.")
                    _ev.baseline += delta
                    _ev.close("aborted NEW product addition due to missing embedding")
                else:
                    new_id = inventory.add_item(label_to_add, current_weight_g=delta)
                    _ev.baseline += delta
                    _ev.close(f"added {new_id} ({label_to_add}, {delta:.0f}g)")

    _labels_last_scan = labels

def _door_cb(channel: int) -> None:
    if GPIO.input(channel) == GPIO.HIGH:
        if _session_active.is_set():
            return
        logger.info("DOOR OPENED (GPIO%d)", channel)
        _session_active.set()
        _init_hardware()
        _ev.state        = _S.IDLE
        _ev.weight_delta = 0.0
        _ev.label        = None
        _ev.top_det      = None
        _ev.started_at   = None
        threading.Thread(target=_scan_loop, daemon=True, name="scan").start()
    else:
        if not _session_active.is_set():
            return
        logger.info("DOOR CLOSED (GPIO%d)", channel)
        _shutdown_hardware()

def main() -> None:
    logger.info("=== Smart Fridge Starting ===")
    subprocess.Popen(
        [sys.executable, os.path.join(os.path.dirname(__file__), "web_app.py")],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    GPIO.setmode(GPIO.BCM)
    GPIO.setup(DOOR_PIN, GPIO.IN, pull_up_down=GPIO.PUD_UP)
    GPIO.add_event_detect(DOOR_PIN, GPIO.BOTH, callback=_door_cb, bouncetime=400)
    inventory.print_inventory()
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        if _session_active.is_set():
            _shutdown_hardware()
    finally:
        GPIO.cleanup()

if __name__ == "__main__":
    main()