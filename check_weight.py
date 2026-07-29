import RPi.GPIO as GPIO
import time
import sys

# Pin Configuration (BCM numbering)
DT_PIN = 14  # Physical Pin 8
SCK_PIN = 15 # Physical Pin 10

# GPIO Setup
GPIO.setwarnings(False)
GPIO.setmode(GPIO.BCM)
GPIO.setup(SCK_PIN, GPIO.OUT)
GPIO.setup(DT_PIN, GPIO.IN)

def read_hx711_raw():
    """
    Reads a raw 24-bit value from the HX711.
    No calibration or translation to grams is applied here.
    """
    data = 0
    
    # Step 1: Wait for DT to go LOW (indicates data is ready)
    timeout = 0
    while GPIO.input(DT_PIN):
        timeout += 1
        if timeout > 500000: # Safety exit if sensor is disconnected
            return None
            
    # Step 2: Shift in 24 bits of data
    for i in range(24):
        GPIO.output(SCK_PIN, True)   # Clock HIGH
        data = (data << 1) | GPIO.input(DT_PIN) # Read bit
        GPIO.output(SCK_PIN, False)  # Clock LOW

    # Step 3: Set Gain for next reading (25th pulse)
    GPIO.output(SCK_PIN, True)
    GPIO.output(SCK_PIN, False)
    
    # Handle 2's complement for negative values
    if data & 0x800000:
        data -= 0x1000000
        
    return data

print("--- HX711 Hardware Connection Test ---")
print(f"Monitoring Pins: DT={DT_PIN} (Pin 8), SCK={SCK_PIN} (Pin 10)")

try:
    while True:
        raw_value = read_hx711_raw()
        
        if raw_value is None:
            print("[ERROR] Sensor not responding. Check VCC/GND and Pin 8/10.")
        else:
            # Displaying the raw number directly from the ADC
            print(f"Raw ADC Value: {raw_value}")
            
        time.sleep(0.3) # Sampling rate
        
except KeyboardInterrupt:
    GPIO.cleanup()
    print("\nTest terminated by user.")
    sys.exit()