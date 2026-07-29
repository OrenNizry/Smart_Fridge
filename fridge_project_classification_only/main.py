"""
main.py — Smart Fridge orchestrator
State machine:
  IDLE → weight drops              → PENDING_DETECTION  (wait for camera)
  IDLE → new label appears          → PENDING_WEIGHT     (wait for weight rise)
  IDLE → weight rises + label seen  → DIRECT_ADD
Door driven by GPIO interrupt (GPIO22).
"""

import time
import threading
import logging
import os
import sys
import json
import socket
import subprocess
import numpy as np

import RPi.GPIO as GPIO
import weight
import detection
import inventory

# ── Config ─────────────────────────────────────────────────────────────────────
DOOR_PIN                  = 22
SCAN_INTERVAL_SEC         = 0.3
WEIGHT_CHANGE_THRESHOLD_G = 15.0
STABLE_READINGS           = 3
STABLE_MAX_VARIANCE_G     = 10.0
EVENT_TIMEOUT_SEC         = 15.0
PRODUCTS_PATH             = "/home/pi/fridge_project/products.json"
LOG_PATH                  = "/home/pi/fridge_project/fridge.log"

# ── Load products ──────────────────────────────────────────────────────────────
with open(PRODUCTS_PATH, "r") as f:
    PRODUCTS = json.load(f)   # {"cottage": {"full_weight_g": 250, ...}, ...}

# ── Logging ────────────────────────────────────────────────────────────────────
os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_PATH, encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger("main")

# Silence picamera2's verbose internal logs
logging.getLogger("picamera2").setLevel(logging.WARNING)
logging.getLogger("picamera2.picamera2").setLevel(logging.WARNING)

# ── State machine ──────────────────────────────────────────────────────────────

class _S:
    IDLE       = "IDLE"
    PENDING_DET = "PENDING_DET"   # weight dropped → waiting for vision
    PENDING_W   = "PENDING_W"     # label appeared → waiting for weight


class Event:
    def __init__(self):
        self.state        = _S.IDLE
        self.weight_delta = 0.0
        self.label        = None
        self.started_at   = None
        self.baseline     = 0.0

    def open(self, state: str, **kw) -> None:
        self.state      = state
        self.started_at = time.time()
        for k, v in kw.items():
            setattr(self, k, v)
        logger.info(f"EVENT OPEN  [{state}] {kw}")

    def close(self, reason: str) -> None:
        logger.info(f"EVENT CLOSE [{self.state}] → IDLE | {reason}")
        self.state        = _S.IDLE
        self.weight_delta = 0.0
        self.label        = None
        self.started_at   = None


_ev             = Event()
_session_active = threading.Event()
_labels_last_scan: set[str] = set()

# ── Hardware ───────────────────────────────────────────────────────────────────

def _init_hardware() -> None:
    logger.info("--- DOOR OPEN: initializing ---")

    # Always release camera before acquiring (handles previous crash)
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

    # NCNN warm-up (pays the 20s cost once at first door open)
    logger.info("NCNN warm-up...")
    detection.model.predict(np.zeros((480, 640, 3), dtype=np.uint8), conf=0.9, verbose=False)
    logger.info("NCNN ready")


def _shutdown_hardware() -> None:
    logger.info("--- DOOR CLOSED: shutting down ---")
    detection.shutdown_camera()
    weight.deactivate()
    logger.info("Restarting process for clean state...")
    GPIO.cleanup()
    os.execv(sys.executable, [sys.executable] + sys.argv)

# ── Weight helper ──────────────────────────────────────────────────────────────

def _stable_weight() -> float | None:
    readings = [weight.get_weight_grams(samples=1) for _ in range(STABLE_READINGS)
                if not time.sleep(0.05)]   # compact loop with sleep
    readings = [r for r in readings if r is not None]
    if not readings:
        return None
    if max(readings) - min(readings) > STABLE_MAX_VARIANCE_G:
        return None
    return sum(readings) / len(readings)


# ── Inventory helpers ──────────────────────────────────────────────────────────

def _remove_closest(label: str, weight_g: float) -> str | None:
    """
    Remove the inventory instance of `label` whose weight is closest to `weight_g`.
    Falls back to FIFO if no weight data available.
    """
    db = inventory.get_inventory()
    candidates = {k: v for k, v in db.items() if v["label"] == label}
    if not candidates:
        logger.warning(f"REMOVE: '{label}' not in inventory")
        return None
    # Pick closest by weight
    best_id = min(candidates, key=lambda k: abs(candidates[k]["current_weight_g"] - weight_g))
    inventory.remove_by_id(best_id)
    logger.info(f"REMOVED {best_id} ({candidates[best_id]['current_weight_g']:.0f}g, "
                f"target was {weight_g:.0f}g)")
    return best_id

# ── Timeout ────────────────────────────────────────────────────────────────────

def _check_timeout() -> None:
    if _ev.state == _S.IDLE:
        return
    elapsed = time.time() - _ev.started_at
    if elapsed < EVENT_TIMEOUT_SEC:
        return
    logger.warning(f"TIMEOUT [{_ev.state}] after {elapsed:.0f}s | "
                   f"delta={_ev.weight_delta:.0f}g | label={_ev.label}")
    if _ev.state == _S.PENDING_DET:
        _ev.baseline += _ev.weight_delta
        logger.warning(f"Baseline adjusted to {_ev.baseline:.0f}g (untracked removal)")
    _ev.close("timeout")

# ── Scan loop ──────────────────────────────────────────────────────────────────

def _scan_loop() -> None:
    global _labels_last_scan
    logger.info("Scan loop started")

    # Warm-up: learn what's already in the fridge before reacting
    time.sleep(1.5)
    try:
        warmup_dets       = detection.get_current_detections()
        _labels_last_scan = {d["label"] for d in warmup_dets}
        logger.info(f"Existing items at door-open: {_labels_last_scan}")
    except Exception as e:
        logger.error(f"Warm-up scan failed: {e}")
        _labels_last_scan = set()

    while _session_active.is_set():
        try:
            _scan_tick()
        except Exception as e:
            logger.error(f"Scan tick crashed: {e}", exc_info=True)
        time.sleep(SCAN_INTERVAL_SEC)

    logger.info("Scan loop ended")


def _scan_tick() -> None:
    """Single scan iteration — separated so exceptions don't kill the loop."""
    global _labels_last_scan

    _check_timeout()

    # Read sensors independently — one failing does not block the other
    w     = _stable_weight()
    delta = (w - _ev.baseline) if w is not None else None

    if w is None:
        logger.debug("Scale unsettled or not responding — skipping weight trigger")

    # Camera always runs regardless of scale status
    try:
        dets   = detection.get_current_detections()
    except Exception as e:
        logger.error(f"Detection failed: {e}")
        dets = []

    labels = {d["label"] for d in dets}
    top    = max(dets, key=lambda d: d["confidence"]) if dets else None

    # ── IDLE ──────────────────────────────────────────────────────────────────
    if _ev.state == _S.IDLE:

        if delta is not None and delta < -WEIGHT_CHANGE_THRESHOLD_G:
            logger.info(f"TRIGGER: weight DROP {delta:.0f}g → waiting for camera")
            _ev.open(_S.PENDING_DET, weight_delta=delta)

        elif delta is not None and delta > WEIGHT_CHANGE_THRESHOLD_G:
            if top:
                new_id = inventory.add_item(top["label"], current_weight_g=delta)
                _ev.baseline += delta
                logger.info(f"ADDED {new_id} ({top['label']}, {delta:.0f}g) "
                            f"| baseline={_ev.baseline:.0f}g")
            else:
                _ev.baseline += delta
                logger.warning(f"Weight rose {delta:.0f}g — no label detected, "
                               f"baseline updated, item NOT tracked")

        else:
            new_labels = labels - _labels_last_scan
            if new_labels:
                new_label = max(
                    [d for d in dets if d["label"] in new_labels],
                    key=lambda d: d["confidence"],
                )["label"]
                logger.info(f"TRIGGER: label '{new_label}' appeared → waiting for weight")
                _ev.open(_S.PENDING_W, label=new_label)

    # ── PENDING_DET — weight dropped, waiting for camera ──────────────────────
    elif _ev.state == _S.PENDING_DET:
        if top:
            removed = _remove_closest(top["label"], abs(_ev.weight_delta))
            _ev.baseline += _ev.weight_delta
            _ev.close(f"removed {removed}")
        else:
            logger.debug(f"PENDING_DET: no label yet... {time.time()-_ev.started_at:.0f}s")

    # ── PENDING_W — label appeared, waiting for weight ─────────────────────────
    elif _ev.state == _S.PENDING_W:
        if delta is not None and delta > WEIGHT_CHANGE_THRESHOLD_G:
            new_id = inventory.add_item(_ev.label, current_weight_g=delta)
            _ev.baseline += delta
            _ev.close(f"added {new_id} ({_ev.label}, {delta:.0f}g)")
        else:
            logger.debug(f"PENDING_W: waiting for weight... "
                         f"{time.time()-_ev.started_at:.0f}s")

    _labels_last_scan = labels
    
# ── Door interrupt ─────────────────────────────────────────────────────────────

def _door_cb(channel: int) -> None:
    if GPIO.input(channel) == GPIO.HIGH:
        if _session_active.is_set():
            return
        logger.info(f"DOOR OPENED (GPIO{channel})")
        _session_active.set()
        _init_hardware()
        _ev.state        = _S.IDLE
        _ev.weight_delta = 0.0
        _ev.label        = None
        _ev.started_at   = None     
        threading.Thread(target=_scan_loop, daemon=True, name="scan").start()
    else:
        if not _session_active.is_set():
            return
        logger.info(f"DOOR CLOSED (GPIO{channel})")
        _shutdown_hardware()

# ── Entry point ────────────────────────────────────────────────────────────────

def main() -> None:
    logger.info("=== Smart Fridge Starting ===")
    GPIO.setmode(GPIO.BCM)
    GPIO.setup(DOOR_PIN, GPIO.IN, pull_up_down=GPIO.PUD_UP)
    GPIO.add_event_detect(DOOR_PIN, GPIO.BOTH, callback=_door_cb, bouncetime=400)
    
    # --- ADDED: Start web_app.py safely ---
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(1)
            # If connect_ex returns anything other than 0, the port is free
            if s.connect_ex(('127.0.0.1', 5002)) != 0:
                logger.info("Starting web_app.py background process...")
                web_app_path = os.path.join(os.path.dirname(__file__), "web_app.py")
                subprocess.Popen([sys.executable, web_app_path])
            else:
                logger.info("web_app.py is already running on port 5002.")
    except Exception as e:
        logger.error(f"Failed to check or start web_app.py: {e}")
    # --------------------------------------

    logger.info(f"Waiting for door (GPIO{DOOR_PIN})...")
    inventory.print_inventory()
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        logger.info("Shutdown requested")
        if _session_active.is_set():
            _shutdown_hardware()
    finally:
        GPIO.cleanup()
        logger.info("Done")


if __name__ == "__main__":
    main()