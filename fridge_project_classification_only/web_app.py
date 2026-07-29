"""
web_app.py — Smart Fridge web dashboard
Runs on port 5002. Do NOT modify main.py.
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flask import Flask, jsonify, request, render_template
import json
import subprocess
import re

try:
    import requests as _requests
except ImportError:
    _requests = None

import inventory

BASE            = os.path.dirname(os.path.abspath(__file__))
PRODUCTS_PATH   = os.path.join(BASE, "products.json")
THRESHOLDS_PATH = os.path.join(BASE, "thresholds.json")
NOTES_PATH      = os.path.join(BASE, "notes.json")
LOG_PATH        = os.path.join(BASE, "fridge.log")

app = Flask(__name__)


# ── JSON helpers ───────────────────────────────────────────────────────────────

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


# ── Startup: ensure thresholds.json and notes.json exist ──────────────────────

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


# ── Routes — views ─────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


# ── Routes — GET API ───────────────────────────────────────────────────────────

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


@app.route("/api/status")
def api_status():
    # main_running
    try:
        result      = subprocess.run(["pgrep", "-f", "main.py"], capture_output=True)
        main_running = result.returncode == 0
    except Exception:
        main_running = False

    # camera_online
    camera_online = False
    if _requests:
        try:
            _requests.get("http://localhost:5001/", timeout=1)
            camera_online = True
        except Exception:
            camera_online = False

    # uptime (Linux-only /proc/uptime)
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

    # last_door_event — parse log in reverse
    last_door_event = "No events yet"
    try:
        if os.path.exists(LOG_PATH):
            with open(LOG_PATH, "r", encoding="utf-8", errors="replace") as f:
                lines = f.readlines()
            for line in reversed(lines):
                if "DOOR CLOSED" in line:
                    m = re.match(r"\d{4}-\d{2}-\d{2} (\d{2}:\d{2})", line)
                    t = m.group(1) if m else ""
                    last_door_event = f"Door closed · {t}"
                    break
                if "DOOR OPEN" in line:
                    m = re.match(r"\d{4}-\d{2}-\d{2} (\d{2}:\d{2})", line)
                    t = m.group(1) if m else ""
                    last_door_event = f"Door opened · {t}"
                    break
    except Exception:
        pass

    return jsonify({
        "main_running":    main_running,
        "camera_online":   camera_online,
        "uptime":          uptime,
        "last_door_event": last_door_event,
    })


def _parse_log_line(line):
    line = line.strip()
    if not line:
        return None

    m        = re.match(r"(\d{4}-\d{2}-\d{2} (\d{2}:\d{2}:\d{2})),", line)
    ts       = m.group(1).replace(" ", "T") if m else ""
    time_str = m.group(2)[:5] if m else ""   # HH:MM

    if "[ADD]" in line:
        item_m = re.search(r"\[ADD\]\s+(\S+)\s+\|[^|]+\|\s*([\d.]+)g", line)
        if item_m:
            return {"time": time_str, "type": "add",
                    "msg": f"+ {item_m.group(1)} added · {item_m.group(2)}g", "ts": ts}
        return {"time": time_str, "type": "add", "msg": "+ item added", "ts": ts}

    if "[REMOVE_BY_ID]" in line:
        item_m = re.search(r"\[REMOVE_BY_ID\]\s+(\S+)", line)
        name = item_m.group(1) if item_m else "item"
        return {"time": time_str, "type": "remove", "msg": f"− {name} removed", "ts": ts}

    if "[REMOVE]" in line:
        item_m = re.search(r"\[REMOVE\]\s+(\S+)\s+\|", line)
        name = item_m.group(1) if item_m else "item"
        return {"time": time_str, "type": "remove", "msg": f"− {name} removed", "ts": ts}

    if "DOOR CLOSED" in line:
        return {"time": time_str, "type": "door", "msg": "Door closed", "ts": ts}

    if "DOOR OPEN" in line:
        return {"time": time_str, "type": "door", "msg": "Door opened", "ts": ts}

    if "[ERROR]" in line or "[CRITICAL]" in line or "ERROR" in line or "Traceback" in line:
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
            lines = f.readlines()
        parsed = [e for line in lines[-200:] if (e := _parse_log_line(line))]
        return jsonify(parsed[-50:])
    except Exception:
        return jsonify([])


# ── Routes — POST API ──────────────────────────────────────────────────────────

@app.route("/api/add", methods=["POST"])
def api_add():
    try:
        data     = request.get_json()
        item_id  = inventory.add_item(data["label"], float(data["weight_g"]))
        return jsonify({"ok": True, "item_id": item_id})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)})


@app.route("/api/remove", methods=["POST"])
def api_remove():
    try:
        data = request.get_json()
        ok   = inventory.remove_by_id(data["item_id"])
        return jsonify({"ok": ok})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)})


@app.route("/api/set_weight", methods=["POST"])
def api_set_weight():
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


@app.route("/api/set_note", methods=["POST"])
def api_set_note():
    try:
        data    = request.get_json()
        item_id = data["item_id"]
        note    = data.get("note", "").strip()
        notes   = _load_json(NOTES_PATH, {})
        if note:
            notes[item_id] = note
        else:
            notes.pop(item_id, None)
        _save_json(NOTES_PATH, notes)
        return jsonify({"ok": True})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)})


@app.route("/api/add_product", methods=["POST"])
def api_add_product():
    try:
        data     = request.get_json()
        label    = data["label"].strip().lower().replace(" ", "_")
        products = _load_json(PRODUCTS_PATH, {})
        products[label] = {
            "full_weight_g": float(data["full_weight_g"]),
            "display_name":  data["display_name"].strip(),
        }
        _save_json(PRODUCTS_PATH, products)
        thresholds = _load_json(THRESHOLDS_PATH, {})
        if label not in thresholds:
            thresholds[label] = 30
            _save_json(THRESHOLDS_PATH, thresholds)
        return jsonify({"ok": True})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)})


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5002, debug=False)
