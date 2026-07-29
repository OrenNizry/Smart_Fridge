import time
import RPi.GPIO as GPIO

# ===== Configuration =====
DT_PIN  = 17   # GPIO BCM
SCK_PIN = 27   # GPIO BCM

GAIN_CHANNEL   = 1     # 1 pulse = channel A gain 128
SAMPLES_TARE   = 20    # number of readings to average during tare
SAMPLES_WEIGHT = 5     # number of readings to average during normal weighing
WARMUP_SECONDS = 0     # thermal stabilization time before tare

# ===== Calibration =====
CALIBRATION_MODE   = False
CALIBRATION_FACTOR = 342.4   # units per gram — replace with your calculated value
ZERO_OFFSET        = 0       # filled automatically by tare()

DRIFT_THRESHOLD = 2.0   # grams — re-tare if reading is between 0.5g and this value

# ==================================

_initialized = False


def initialize():
    """Set up GPIO pins for HX711. Safe to call multiple times."""
    global _initialized
    if _initialized:
        return
    if GPIO.getmode() is None:
        GPIO.setmode(GPIO.BCM)
    GPIO.setup(SCK_PIN, GPIO.OUT)
    GPIO.setup(DT_PIN, GPIO.IN, pull_up_down=GPIO.PUD_UP)
    GPIO.output(SCK_PIN, False)
    _initialized = True


def deactivate():
    """Set SCK low to idle the sensor (does not clean up GPIO)."""
    if _initialized:
        GPIO.output(SCK_PIN, False)


def cleanup():
    """Mark module as uninitialized. Caller is responsible for GPIO.cleanup()."""
    global _initialized
    _initialized = False


def _read_raw() -> int | None:
    """Single raw read from HX711. Returns None on timeout."""
    timeout = 0
    while GPIO.input(DT_PIN) == 1:
        timeout += 1
        if timeout > 500_000:
            return None
        time.sleep(0.000001)

    count = 0
    for _ in range(24):
        GPIO.output(SCK_PIN, True)
        count <<= 1
        GPIO.output(SCK_PIN, False)
        if GPIO.input(DT_PIN) == 0:
            count += 1

    # Gain pulses — channel A gain 128 (one extra pulse)
    for _ in range(GAIN_CHANNEL):
        GPIO.output(SCK_PIN, True)
        GPIO.output(SCK_PIN, False)

    # Convert to signed integer (two's complement 24-bit)
    if count & 0x800000:
        count -= 0x1000000

    return count


def _average_raw(samples: int) -> float | None:
    """Average of N raw readings, filters out None values."""
    readings = []
    for _ in range(samples):
        val = _read_raw()
        if val is not None:
            readings.append(val)
        time.sleep(0.01)
    if not readings:
        return None
    return sum(readings) / len(readings)


def warmup(seconds: int = WARMUP_SECONDS):
    """Clock the sensor continuously to let it stabilize thermally."""
    print(f"\n  Warming up sensor for {seconds} seconds...")
    start = time.time()
    while time.time() - start < seconds:
        _read_raw()
        elapsed = int(time.time() - start)
        print(f"\r  Warming up... {elapsed}/{seconds}s", end="", flush=True)
        time.sleep(0.5)
    print("\n  Warmup done.")


def tare(samples: int = SAMPLES_TARE, silent: bool = False) -> bool:
    """Zero out the current weight (empty platform/container)."""
    global ZERO_OFFSET
    if not silent:
        print(f"  Tare — reading {samples} samples...")
    avg = _average_raw(samples)
    if avg is None:
        if not silent:
            print("  ERROR: Tare failed — sensor not responding.")
        return False
    ZERO_OFFSET = avg
    if not silent:
        print(f"  Tare done (offset = {ZERO_OFFSET:.0f})")
    return True


def get_weight_grams(samples: int = SAMPLES_WEIGHT) -> float | None:
    """
    Returns weight in grams after subtracting offset and dividing by CALIBRATION_FACTOR.
    Returns None if sensor is not responding.
    """
    avg = _average_raw(samples)
    if avg is None:
        return None
    return (avg - ZERO_OFFSET) / CALIBRATION_FACTOR


def get_weight_kg(samples: int = SAMPLES_WEIGHT) -> float | None:
    g = get_weight_grams(samples)
    return g / 1000.0 if g is not None else None


def run_calibration():
    """
    Interactive calibration mode.
    Guides the user through tare + known weight measurement
    and prints the CALIBRATION_FACTOR to copy into the script.
    """
    print("\n" + "=" * 45)
    print("  CALIBRATION MODE")
    print("=" * 45)

    warmup()

    input("\n  Step 1: Make sure the scale is EMPTY, then press ENTER...")
    if not tare(samples=20):
        print("  Cannot continue without a successful tare.")
        return

    while True:
        try:
            known = float(input("\n  Step 2: Enter the known weight in grams (e.g. 200): "))
            if known <= 0:
                print("  Weight must be greater than 0.")
                continue
            break
        except ValueError:
            print("  Invalid input — please enter a number.")

    input(f"\n  Step 3: Place the {known}g weight on the scale, then press ENTER...")
    print("  Measuring...")
    raw = _average_raw(20)

    if raw is None:
        print("  ERROR: Sensor not responding — check wiring.")
        return

    factor = (raw - ZERO_OFFSET) / known

    print("\n" + "-" * 45)
    print(f"  Raw reading  : {raw:.1f}")
    print(f"  Zero offset  : {ZERO_OFFSET:.1f}")
    print(f"  Net raw      : {raw - ZERO_OFFSET:.1f}")
    print(f"  Known weight : {known} g")
    print("-" * 45)
    print(f"\n  Calibration successful!")
    print(f"  Copy this into your script:\n")
    print(f"      CALIBRATION_FACTOR = {factor:.4f}")
    print(f"\n  Then set CALIBRATION_MODE = False and re-run.\n")


def run_scale():
    """
    Normal weighing mode.
    Warms up, tares, then continuously prints weight with auto re-tare on drift.
    """
    print("\n" + "=" * 45)
    print("  HX711 Scale  |  GPIO DT=17  SCK=27")
    print("=" * 45)

    warmup()

    input("\n  Remove all load from the scale and press ENTER to tare...")
    if not tare():
        print("  Cannot continue without a successful tare.")
        GPIO.cleanup()
        raise SystemExit

    print("\n  Weighing started — press Ctrl+C to stop")
    print("  (Press T at any time to manually re-tare)\n")

    try:
        while True:
            g = get_weight_grams()

            if g is None:
                print("  WARNING: Sensor not responding — check wiring.")
            else:
                if 0.5 < abs(g) < DRIFT_THRESHOLD:
                    tare(samples=10, silent=True)
                    g = 0.0

                kg = g / 1000.0
                bar_len = max(0, min(40, int(g / 25)))
                bar = "█" * bar_len + "░" * (40 - bar_len)
                print(f"  [{bar}]  {g:>8.1f} g  ({kg:.3f} kg)")

            time.sleep(0.5)

    except KeyboardInterrupt:
        print("\n  Stopped.")


# ==================================
# Entry point
# ==================================
if __name__ == "__main__":
    initialize()
    try:
        if CALIBRATION_MODE:
            run_calibration()
        else:
            run_scale()
    finally:
        GPIO.cleanup()
