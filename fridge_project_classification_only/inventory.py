"""
inventory.py — Smart Fridge data layer + CLI
============================================
Each physical product instance gets a unique ID (e.g. cottage_1, cottage_2).
Full product weights loaded from products.json — single source of truth.
Run directly:  python inventory.py
"""

import json
import os
import logging
from datetime import datetime

logger = logging.getLogger("inventory")

DB_PATH       = "/home/pi/fridge_project/inventory.json"
LOG_PATH      = "/home/pi/fridge_project/fridge.log"
PRODUCTS_PATH = "/home/pi/fridge_project/products.json"

# ── Product registry — single source of truth from products.json ───────────────
with open(PRODUCTS_PATH, "r", encoding="utf-8") as f:
    _products_data = json.load(f)

PRODUCT_REGISTRY: dict[str, float] = {
    label: data["full_weight_g"]
    for label, data in _products_data.items()
}

# ── Internal helpers ───────────────────────────────────────────────────────────

def _load() -> dict:
    if not os.path.exists(DB_PATH):
        logger.info("Inventory file not found — starting empty.")
        return {}
    try:
        with open(DB_PATH, "r", encoding="utf-8") as f:
            content = f.read().strip()
            if not content:
                logger.warning("Inventory file is empty — starting empty.")
                return {}
            return json.loads(content)
    except json.JSONDecodeError as e:
        logger.error(f"Inventory file corrupted ({e}) — starting empty.")
        return {}


def _save(db: dict) -> None:
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    tmp = DB_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(db, f, indent=2, ensure_ascii=False)
    os.replace(tmp, DB_PATH)
    logger.debug(f"Inventory saved ({len(db)} items).")


def _next_id(db: dict, label: str) -> str:
    """
    Generate next sequential ID for a label.
    If cottage_1 and cottage_3 exist → returns cottage_4.
    """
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


# ── Public API ─────────────────────────────────────────────────────────────────

def add_item(label: str, current_weight_g: float) -> str:
    """Add a new physical instance. Returns generated ID e.g. 'cottage_2'."""
    db = _load()
    full_weight = PRODUCT_REGISTRY.get(label)
    if full_weight is None:
        logger.warning(
            f"Label '{label}' not in products.json — "
            f"treating detected weight ({current_weight_g:.1f}g) as 100%."
        )
        full_weight = current_weight_g

    item_id = _next_id(db, label)
    percent  = _calc_percent(current_weight_g, full_weight)
    now      = datetime.now().isoformat()

    db[item_id] = {
        "label":             label,
        "current_weight_g":  round(current_weight_g, 1),
        "full_weight_g":     full_weight,
        "percent_remaining": percent,
        "added_at":          now,
        "last_updated":      now,
    }
    _save(db)
    logger.info(
        f"[ADD]    {item_id:<15} | {label:<10} | "
        f"{current_weight_g:>6.1f}g / {full_weight:.0f}g | {percent:.1f}%"
    )
    return item_id


def remove_item(label: str) -> str | None:
    """
    Remove one instance of label — FIFO (oldest added first).
    Returns removed item_id, or None if label not found.
    """
    db = _load()
    candidates = {k: v for k, v in db.items() if v["label"] == label}
    if not candidates:
        logger.warning(f"[REMOVE] Label '{label}' not found in inventory.")
        return None

    oldest_id = min(candidates, key=lambda k: candidates[k]["added_at"])
    item = db.pop(oldest_id)
    _save(db)
    logger.info(
        f"[REMOVE] {oldest_id:<15} | {label:<10} | "
        f"was {item['current_weight_g']:.1f}g ({item['percent_remaining']}%)"
    )
    return oldest_id


def remove_by_id(item_id: str) -> bool:
    """Remove a specific instance by exact ID. Returns True if removed."""
    db = _load()
    if item_id not in db:
        logger.warning(f"[REMOVE_BY_ID] ID '{item_id}' not found.")
        return False
    item = db.pop(item_id)
    _save(db)
    logger.info(
        f"[REMOVE_BY_ID] {item_id} | {item['label']} | "
        f"was {item['current_weight_g']:.1f}g ({item['percent_remaining']}%)"
    )
    return True


def set_weight(item_id: str, weight_g: float) -> bool:
    """Manually override the weight of an existing item."""
    db = _load()
    if item_id not in db:
        logger.warning(f"[SET_WEIGHT] ID '{item_id}' not found.")
        return False
    db[item_id]["current_weight_g"]  = round(weight_g, 1)
    db[item_id]["percent_remaining"] = _calc_percent(weight_g, db[item_id]["full_weight_g"])
    db[item_id]["last_updated"]      = datetime.now().isoformat()
    _save(db)
    logger.info(f"[SET_WEIGHT] {item_id} → {weight_g:.1f}g ({db[item_id]['percent_remaining']}%)")
    return True


def reset_to_full(item_id: str) -> bool:
    """Reset an item to 100% (its full product weight)."""
    db = _load()
    if item_id not in db:
        logger.warning(f"[RESET] ID '{item_id}' not found.")
        return False
    full = db[item_id]["full_weight_g"]
    db[item_id]["current_weight_g"]  = full
    db[item_id]["percent_remaining"] = 100.0
    db[item_id]["last_updated"]      = datetime.now().isoformat()
    _save(db)
    logger.info(f"[RESET] {item_id} reset to 100% ({full:.0f}g).")
    return True


def get_inventory() -> dict:
    return _load()

def label_in_inventory(label: str) -> bool:
    return any(v["label"] == label for v in _load().values())

def count_by_label(label: str) -> int:
    return sum(1 for v in _load().values() if v["label"] == label)


# ── Display ────────────────────────────────────────────────────────────────────

def print_inventory() -> None:
    db = _load()
    print()
    if not db:
        print("  [ Inventory is empty ]")
        print()
        return
    print("=" * 72)
    print(f"  {'ID':<16} {'Label':<10} {'Current':>8}  {'Full':>6}  {'%':>5}  Level")
    print("=" * 72)
    for item_id, item in sorted(db.items()):
        pct    = item["percent_remaining"]
        filled = int(pct / 5)
        bar    = "█" * filled + "░" * (20 - filled)
        icon   = "🟢" if pct > 50 else ("🟡" if pct > 20 else "🔴")
        print(
            f"  {item_id:<16} {item['label']:<10} "
            f"{item['current_weight_g']:>6.0f}g  {item['full_weight_g']:>4.0f}g  "
            f"{pct:>4.1f}%  {icon} [{bar}]"
        )
    print("=" * 72)
    print()


# ── CLI ────────────────────────────────────────────────────────────────────────

def _setup_cli_logging() -> None:
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.FileHandler(LOG_PATH, encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )


if __name__ == "__main__":
    _setup_cli_logging()
    while True:
        print("\n=== Smart Fridge — Inventory Manager ===")
        print("  1. Show inventory")
        print("  2. Add item manually")
        print("  3. Remove item by ID")
        print("  4. Set item weight manually")
        print("  5. Reset item to 100% full")
        print("  6. Show product registry")
        print("  7. Exit")
        choice = input("Choice: ").strip()

        if choice == "1":
            print_inventory()

        elif choice == "2":
            labels = list(PRODUCT_REGISTRY.keys())
            print(f"  Available: {', '.join(labels)}")
            label = input("  Label: ").strip().lower()
            if label not in PRODUCT_REGISTRY:
                print("  ⚠  Unknown label."); continue
            try:
                w = float(input(f"  Weight in grams (full={PRODUCT_REGISTRY[label]:.0f}g): "))
            except ValueError:
                print("  ⚠  Invalid number."); continue
            print(f"  ✅ Added as '{add_item(label, w)}'.")

        elif choice == "3":
            print_inventory()
            item_id = input("  Item ID to remove: ").strip()
            print(f"  {'✅ Removed.' if remove_by_id(item_id) else '⚠  ID not found.'}")

        elif choice == "4":
            print_inventory()
            item_id = input("  Item ID: ").strip()
            try:
                w = float(input("  New weight in grams: "))
            except ValueError:
                print("  ⚠  Invalid number."); continue
            print(f"  {'✅ Updated.' if set_weight(item_id, w) else '⚠  ID not found.'}")

        elif choice == "5":
            print_inventory()
            item_id = input("  Item ID to reset: ").strip()
            print(f"  {'✅ Reset to 100%.' if reset_to_full(item_id) else '⚠  ID not found.'}")

        elif choice == "6":
            print("\n  Product Registry (from products.json):")
            for lbl, w in PRODUCT_REGISTRY.items():
                print(f"    {lbl:<12}  full weight = {w:.0f}g")

        elif choice == "7":
            print("  Goodbye."); break