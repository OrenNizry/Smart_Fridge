"""
web_app.py — Smart Fridge web dashboard
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flask import Flask, jsonify, request, render_template
import json
import subprocess
import re
import logging
from werkzeug.serving import WSGIRequestHandler

try:
    import requests as _requests
except ImportError:
    _requests = None

# ── Config ─────────────────────────────────────────────────────────────────────
BASE            = "/home/pi/embedded_project"
PRODUCTS_PATH   = os.path.join(BASE, "products.json")
THRESHOLDS_PATH = os.path.join(BASE, "thresholds.json")
NOTES_PATH      = os.path.join(BASE, "notes.json")
LOG_PATH        = os.path.join(BASE, "fridge.log")
PENDING_PATH    = os.path.join(BASE, "pending_product.json")

# FIX #2 (complement): reload flag is now primarily raised by inventory.register_new_product.
# web_app no longer needs to raise it after api_add_product — inventory.py handles it.
# The constant is kept here only as a fallback reference; the flag write below is removed.
RELOAD_FLAG     = os.path.join(BASE, "models", "reload_gallery.flag")

# --- Route all web_app actions to the shared fridge.log ---
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler(LOG_PATH, encoding="utf-8")]
)

# --- Silence Flask/Werkzeug HTTP request logs ---
log = logging.getLogger('werkzeug')
log.setLevel(logging.ERROR)
log.disabled = True

class QuietHandler(WSGIRequestHandler):
    def log_request(self, code='-', size='-'):
        pass

import inventory
app = Flask(__name__)
app.logger.disabled = True

def _load_json(path, default):
    if not os.path.exists(path):
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default

def _save_json(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)

def _init_persistent_files():
    products   = _load_json(PRODUCTS_PATH, {})
    thresholds = _load_json(THRESHOLDS_PATH, {})
    changed    = False
    for label in products:
        if label not in thresholds:
            thresholds[label] = 30
            changed = True
    if changed or not os.path.exists(THRESHOLDS_PATH):
        _save_json(THRESHOLDS_PATH, thresholds)
    if not os.path.exists(NOTES_PATH):
        _save_json(NOTES_PATH, {})

_init_persistent_files()

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/inventory")
def api_inventory():
    items      = inventory.get_inventory()
    notes      = _load_json(NOTES_PATH, {})
    thresholds = _load_json(THRESHOLDS_PATH, {})
    for item_id, item in items.items():
        item["note"] = notes.get(item_id, "")
    return jsonify({"items": items, "thresholds": thresholds})

@app.route("/api/products")
def api_products():
    return jsonify(_load_json(PRODUCTS_PATH, {}))

@app.route("/api/pending_new_product", methods=["GET"])
def api_pending_new():
    try:
        if os.path.exists(PENDING_PATH):
            with open(PENDING_PATH, "r", encoding="utf-8") as f: 
                return jsonify(json.load(f))
    except Exception: pass
    return jsonify({"pending": False})

@app.route("/api/rename_product", methods=["POST"])
def api_rename_product():
    try:
        data = request.get_json()
        old_label = data["old_label"]
        display_name = data["display_name"].strip()
        new_label = display_name.lower().replace(" ", "_").replace("-", "_")
        
        if inventory.rename_product(old_label, new_label, display_name):
            if os.path.exists(PENDING_PATH):
                os.remove(PENDING_PATH)
            return jsonify({"ok": True})
        else:
            return jsonify({"ok": False, "error": "Rename failed internally."})
    except Exception as e: 
        return jsonify({"ok": False, "error": str(e)})

@app.route("/api/dismiss_pending", methods=["POST"])
def api_dismiss_pending():
    try:
        if os.path.exists(PENDING_PATH): 
            os.remove(PENDING_PATH)
        return jsonify({"ok": True})
    except Exception: 
        return jsonify({"ok": False})
@app.route("/api/status")
def api_status():
    try:
        main_running = subprocess.run(
            ["pgrep", "-f", "main.py"], capture_output=True
        ).returncode == 0
    except Exception:
        main_running = False

    camera_online = False
    if _requests:
        try:
            _requests.get("http://localhost:5001/", timeout=1)
            camera_online = True
        except Exception:
            pass

    uptime = "N/A"
    try:
        with open("/proc/uptime", "r") as f:
            secs = int(float(f.read().split()[0]))
        days  = secs // 86400
        hours = (secs % 86400) // 3600
        mins  = (secs % 3600) // 60
        if days > 0:
            uptime = f"{days}d {hours}h"
        elif hours > 0:
            uptime = f"{hours}h {mins}m"
        else:
            uptime = f"{mins}m"
    except Exception:
        pass

    last_door_event = "No events yet"
    try:
        if os.path.exists(LOG_PATH):
            with open(LOG_PATH, "r", encoding="utf-8", errors="replace") as f:
                for line in reversed(f.readlines()):
                    if "DOOR CLOSED" in line or "DOOR OPEN" in line:
                        m     = re.match(r"\d{4}-\d{2}-\d{2} (\d{2}:\d{2})", line)
                        t     = m.group(1) if m else ""
                        state = "closed" if "CLOSED" in line else "opened"
                        last_door_event = f"Door {state} · {t}"
                        break
    except Exception:
        pass

    return jsonify({
        "main_running":    main_running,
        "camera_online":   camera_online,
        "uptime":          uptime,
        "last_door_event": last_door_event
    })

def _parse_log_line(line):
    line = line.strip()
    if not line:
        return None
    m       = re.match(r"(\d{4}-\d{2}-\d{2} (\d{2}:\d{2}:\d{2}))[,\.]", line)
    ts      = (m.group(1).replace(" ", "T")) if m else ""
    time_str = m.group(2)[:5] if m else ""

    if "[ADD]" in line:
        item_m = re.search(r"\[ADD\]\s+(\S+)\s+\|[^|]+\|\s*([\d.]+)g", line)
        if item_m:
            return {"time": time_str, "type": "add",
                    "msg": f"+ {item_m.group(1)} added · {item_m.group(2)}g", "ts": ts}
        return {"time": time_str, "type": "add", "msg": "+ item added", "ts": ts}

    if "[REMOVE_BY_ID]" in line or "[REMOVE]" in line:
        item_m = re.search(r"\[REMOVE(?:_BY_ID)?\]\s+(\S+)", line)
        label  = item_m.group(1) if item_m else "item"
        return {"time": time_str, "type": "remove", "msg": f"− {label} removed", "ts": ts}

    if "DOOR CLOSED" in line:
        return {"time": time_str, "type": "door", "msg": "Door closed", "ts": ts}
    if "DOOR OPEN" in line:
        return {"time": time_str, "type": "door", "msg": "Door opened", "ts": ts}

    if "[REGISTER]" in line:
        return {"time": time_str, "type": "add", "msg": line.strip()[-100:], "ts": ts}

    if any(e in line for e in ["[ERROR]", "[CRITICAL]", "Traceback"]):
        msg_m = re.search(r"\[(ERROR|CRITICAL|WARNING)\]\s*(.*)", line)
        msg   = msg_m.group(2)[:100] if msg_m else line.strip()[-100:]
        return {"time": time_str, "type": "error", "msg": msg, "ts": ts}

    return None

@app.route("/api/log")
def api_log():
    if not os.path.exists(LOG_PATH):
        return jsonify([])
    try:
        with open(LOG_PATH, "r", encoding="utf-8", errors="replace") as f:
            parsed = [
                e for line in f.readlines()[-200:]
                if (e := _parse_log_line(line))
            ]
        return jsonify(parsed[-50:])
    except Exception:
        return jsonify([])

@app.route("/api/add", methods=["POST"])
def api_add():
    try:
        data    = request.get_json()
        item_id = inventory.add_item(data["label"], float(data["weight_g"]))
        return jsonify({"ok": True, "item_id": item_id})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)})

@app.route("/api/remove", methods=["POST"])
def api_remove():
    try:
        return jsonify({"ok": inventory.remove_by_id(request.get_json()["item_id"])})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)})

@app.route("/api/set_weight", methods=["POST"])
def api_set_weight():
    """
    FIX #6: Call request.get_json() once and reuse the result.
    Previously called twice, which could return None on the second call
    in Flask once the request stream is consumed.
    """
    try:
        data = request.get_json()
        ok   = inventory.set_weight(data["item_id"], float(data["weight_g"]))
        return jsonify({"ok": ok})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)})

@app.route("/api/set_threshold", methods=["POST"])
def api_set_threshold():
    try:
        data       = request.get_json()
        thresholds = _load_json(THRESHOLDS_PATH, {})
        thresholds[data["label"]] = int(data["threshold"])
        _save_json(THRESHOLDS_PATH, thresholds)
        return jsonify({"ok": True})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)})

@app.route("/api/add_product", methods=["POST"])
def api_add_product():
    """
    FIX #2 (complement): reload flag is no longer raised here.
    inventory.register_new_product now raises the flag itself,
    ensuring detection.py reloads the gallery regardless of call origin.
    """
    try:
        data         = request.get_json()
        label        = data["label"].strip().lower().replace(" ", "_")
        display_name = data["display_name"].strip()
        full_weight_g = float(data["full_weight_g"])

        embedding = None
        if os.path.exists(PENDING_PATH):
            with open(PENDING_PATH, "r", encoding="utf-8") as f:
                embedding = json.load(f).get("embedding")

        if not embedding:
            return jsonify({
                "ok":    False,
                "error": "Missing image vector data. Please remove and place the item again."
            })

        if inventory.register_new_product(label, display_name, full_weight_g, embedding):
            # Flag is raised inside register_new_product — no need to write it here
            if os.path.exists(PENDING_PATH):
                os.remove(PENDING_PATH)
            return jsonify({"ok": True})
        else:
            return jsonify({"ok": False, "error": "Internal registry error."})

    except Exception as e:
        return jsonify({"ok": False, "error": str(e)})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5002, debug=False, request_handler=QuietHandler)