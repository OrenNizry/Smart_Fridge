"""
inventory.py — Smart Fridge data layer + CLI
"""

import json
import os
import logging
from datetime import datetime

logger = logging.getLogger("inventory")

# ── Config ─────────────────────────────────────────────────────────────────────
DB_PATH       = "/home/pi/embedded_project/inventory.json"
LOG_PATH      = "/home/pi/embedded_project/fridge.log"
PRODUCTS_PATH = "/home/pi/embedded_project/products.json"
GALLERY_PATH  = "/home/pi/embedded_project/models/gallery_init.json"

# FIX #2: Define reload flag path here so register_new_product can raise it
# regardless of whether the call came from web_app or directly from this module.
RELOAD_FLAG   = "/home/pi/embedded_project/models/reload_gallery.flag"

with open(PRODUCTS_PATH, "r", encoding="utf-8") as f:
    _products_data = json.load(f)

PRODUCT_REGISTRY: dict[str, float] = {
    label: data["full_weight_g"]
    for label, data in _products_data.items()
}

def _load() -> dict:
    if not os.path.exists(DB_PATH):
        return {}
    try:
        with open(DB_PATH, "r", encoding="utf-8") as f:
            content = f.read().strip()
            return json.loads(content) if content else {}
    except json.JSONDecodeError:
        return {}

def _save(db: dict) -> None:
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    tmp = DB_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(db, f, indent=2, ensure_ascii=False)
    os.replace(tmp, DB_PATH)

def _next_id(db: dict, label: str) -> str:
    nums = []
    for key in db:
        if key.startswith(f"{label}_"):
            suffix = key[len(label) + 1:]
            if suffix.isdigit():
                nums.append(int(suffix))
    return f"{label}_{max(nums) + 1 if nums else 1}"

def _calc_percent(current_g: float, full_g: float) -> float:
    if full_g <= 0:
        return 0.0
    return round(min(100.0, max(0.0, (current_g / full_g) * 100)), 1)

def add_item(label: str, current_weight_g: float) -> str:
    db          = _load()
    full_weight = PRODUCT_REGISTRY.get(label, current_weight_g)
    item_id     = _next_id(db, label)
    percent     = _calc_percent(current_weight_g, full_weight)
    now         = datetime.now().isoformat()

    db[item_id] = {
        "label":             label,
        "current_weight_g":  round(current_weight_g, 1),
        "full_weight_g":     full_weight,
        "percent_remaining": percent,
        "added_at":          now,
        "last_updated":      now,
    }
    _save(db)
    logger.info("[ADD]    %-15s | %-10s | %6.1fg / %.0fg | %.1f%%",
                item_id, label, current_weight_g, full_weight, percent)
    return item_id

def register_new_product(label: str, display_name: str, full_weight_g: float, embedding: list) -> bool:
    """
    Register a new product into products.json, gallery_init.json, thresholds.json,
    and inventory. Also writes the reload flag so detection.py reloads the gallery
    in real time — regardless of whether this is called from web_app or directly.

    FIX #2: reload flag is now raised here, not only in web_app.py.
    """
    try:
        # 1. Update products registry
        with open(PRODUCTS_PATH, "r", encoding="utf-8") as f:
            products_data = json.load(f)
        products_data[label] = {"full_weight_g": full_weight_g, "display_name": display_name}
        with open(PRODUCTS_PATH, "w", encoding="utf-8") as f:
            json.dump(products_data, f, indent=2, ensure_ascii=False)
        PRODUCT_REGISTRY[label] = full_weight_g

        # 2. Add centroid to gallery
        with open(GALLERY_PATH, "r", encoding="utf-8") as f:
            gallery_data = json.load(f)
        gallery_data["centroids"][label] = embedding
        with open(GALLERY_PATH, "w", encoding="utf-8") as f:
            json.dump(gallery_data, f, indent=2)

        # 3. Add default alert threshold if not present
        thresholds_path = "/home/pi/embedded_project/thresholds.json"
        if os.path.exists(thresholds_path):
            with open(thresholds_path, "r", encoding="utf-8") as f:
                thresh_data = json.load(f)
            if label not in thresh_data:
                thresh_data[label] = 30
                with open(thresholds_path, "w", encoding="utf-8") as f:
                    json.dump(thresh_data, f, indent=2, ensure_ascii=False)

        # 4. Add first inventory entry
        add_item(label, full_weight_g)

        # FIX #2: Raise the reload flag so detection.py picks up the new centroid
        # immediately without requiring a process restart.
        with open(RELOAD_FLAG, "w") as f:
            f.write("reload")
        logger.info("[REGISTER] New product '%s' registered. Gallery reload flag raised.", label)

        return True

    except Exception as e:
        logger.error("Failed to register new product '%s': %s", label, e)
        return False
def auto_register_unknown_product(weight_g: float, embedding: list) -> str | None:
    idx = 1
    while True:
        label = f"unknown_product_{idx}"
        if label not in PRODUCT_REGISTRY:
            break
        idx += 1
        
    display_name = f"Unknown Product {idx}"
    success = register_new_product(label, display_name, weight_g, embedding)
    return label if success else None

def rename_product(old_label: str, new_label: str, new_display_name: str) -> bool:
    try:
        # 1. Update products.json
        with open(PRODUCTS_PATH, "r", encoding="utf-8") as f:
            prods = json.load(f)
        if old_label in prods:
            prods[new_label] = prods.pop(old_label)
            prods[new_label]["display_name"] = new_display_name
            with open(PRODUCTS_PATH, "w", encoding="utf-8") as f:
                json.dump(prods, f, indent=2, ensure_ascii=False)
            
            if old_label in PRODUCT_REGISTRY:
                PRODUCT_REGISTRY[new_label] = PRODUCT_REGISTRY.pop(old_label)
                PRODUCT_REGISTRY[new_label] = prods[new_label]["full_weight_g"]

        # 2. Update gallery_init.json (With bulletproof classes update)
        gallery_path = "/home/pi/embedded_project/models/gallery_init.json"
        with open(gallery_path, "r", encoding="utf-8") as f:
            gal = json.load(f)
            
        if old_label in gal.get("centroids", {}):
            gal["centroids"][new_label] = gal["centroids"].pop(old_label)
            
            # --- Bulletproof classes update ---
            if "classes" not in gal:
                gal["classes"] = []
            if old_label in gal["classes"]:
                gal["classes"].remove(old_label)
            if new_label not in gal["classes"]:
                gal["classes"].append(new_label)
            gal["classes"].sort()
            # ----------------------------------
            
            with open(gallery_path, "w", encoding="utf-8") as f:
                json.dump(gal, f, indent=2)

        # 3. Update thresholds.json
        thresh_path = "/home/pi/embedded_project/thresholds.json"
        if os.path.exists(thresh_path):
            with open(thresh_path, "r", encoding="utf-8") as f:
                thr = json.load(f)
            if old_label in thr:
                thr[new_label] = thr.pop(old_label)
                with open(thresh_path, "w", encoding="utf-8") as f:
                    json.dump(thr, f, indent=2, ensure_ascii=False)

        # 4. Update inventory.json
        db = _load()
        changed = False
        new_db = {}
        for item_id, item_data in db.items():
            if item_data["label"] == old_label:
                item_data["label"] = new_label
                changed = True
            
            # Update IDs dynamically if they contained the old label
            if item_id.startswith(old_label + "_"):
                new_id = item_id.replace(old_label, new_label, 1)
                new_db[new_id] = item_data
                changed = True
            else:
                new_db[item_id] = item_data

        if changed:
            _save(new_db)

        # 5. Trigger reload flag for the camera thread
        with open("/home/pi/embedded_project/models/reload_gallery.flag", "w") as f:
            f.write("reload")

        logger.info(f"Renamed {old_label} -> {new_label}")
        return True
    except Exception as e:
        logger.error(f"Failed to rename product: {e}")
        return False
        
def remove_item(label: str) -> str | None:
    db         = _load()
    candidates = {k: v for k, v in db.items() if v["label"] == label}
    if not candidates:
        return None
    oldest_id = min(candidates, key=lambda k: candidates[k]["added_at"])
    item      = db.pop(oldest_id)
    _save(db)
    logger.info("[REMOVE] %-15s | %-10s | was %.1fg", oldest_id, label, item["current_weight_g"])
    return oldest_id

def remove_by_id(item_id: str) -> bool:
    db = _load()
    if item_id not in db:
        return False
    item = db.pop(item_id)
    _save(db)
    logger.info("[REMOVE_BY_ID] %s | %s | was %.1fg", item_id, item["label"], item["current_weight_g"])
    return True

def set_weight(item_id: str, weight_g: float) -> bool:
    db = _load()
    if item_id not in db:
        return False
    db[item_id]["current_weight_g"]  = round(weight_g, 1)
    db[item_id]["percent_remaining"] = _calc_percent(weight_g, db[item_id]["full_weight_g"])
    db[item_id]["last_updated"]      = datetime.now().isoformat()
    _save(db)
    return True

def reset_to_full(item_id: str) -> bool:
    db = _load()
    if item_id not in db:
        return False
    full = db[item_id]["full_weight_g"]
    db[item_id]["current_weight_g"]  = full
    db[item_id]["percent_remaining"] = 100.0
    db[item_id]["last_updated"]      = datetime.now().isoformat()
    _save(db)
    return True

def get_inventory() -> dict:
    return _load()

def label_in_inventory(label: str) -> bool:
    return any(v["label"] == label for v in _load().values())

def count_by_label(label: str) -> int:
    return sum(1 for v in _load().values() if v["label"] == label)

def print_inventory() -> None:
    db = _load()
    print()
    if not db:
        print("  [ Inventory is empty ]\n")
        return
    print("=" * 72)
    print(f"  {'ID':<16} {'Label':<10} {'Current':>8}  {'Full':>6}  {'%':>5}  Level")
    print("=" * 72)
    for item_id, item in sorted(db.items()):
        pct    = item["percent_remaining"]
        filled = int(pct / 5)
        bar    = "█" * filled + "░" * (20 - filled)
        icon   = "🟢" if pct > 50 else ("🟡" if pct > 20 else "🔴")
        print(f"  {item_id:<16} {item['label']:<10} {item['current_weight_g']:>6.0f}g  "
              f"{item['full_weight_g']:>4.0f}g  {pct:>4.1f}%  {icon} [{bar}]")
    print("=" * 72)
    print()

def _setup_cli_logging() -> None:
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    )

if __name__ == "__main__":
    _setup_cli_logging()
    while True:
        print("\n=== Smart Fridge — Inventory Manager ===")
        print("  1. Show inventory\n  2. Exit")
        if input("Choice: ").strip() == "1":
            print_inventory()
        else:
            break