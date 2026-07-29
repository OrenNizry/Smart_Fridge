#!/usr/bin/env python3
from picamera2 import Picamera2
import cv2
import os
from flask import Flask, Response
import threading
import sys
import select
import termios
import tty

PRODUCT_NAME = "test_pictures"  # Change this to your product name
SAVE_DIR = "/home/pi/dataset/test_pictures"
os.makedirs(SAVE_DIR, exist_ok=True)

picam2 = Picamera2()
config = picam2.create_preview_configuration(main={"size": (640, 480)})
picam2.configure(config)
picam2.start()

app = Flask(__name__)

count = 0

count = 0

def generate_frames():
    while True:
        # Capture frame
        frame = picam2.capture_array()
        
        # Convert to BGR for OpenCV
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        
        # Convert to JPEG
        ret, buffer = cv2.imencode('.jpg', frame_bgr)
        frame_bytes = buffer.tobytes()
        
        # Stream the frame
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/')
def index():
    return """
    <html>
      <head>
        <title>Camera Live View</title>
        <style>
            body { font-family: Arial; text-align: center; background: #2c3e50; color: white; }
            img { border: 5px solid #34495e; border-radius: 10px; max-width: 90%; }
        </style>
      </head>
      <body>
        <h1>Camera Live View</h1>
        <img src="/video_feed">
        <p>Press space in terminal to capture images</p>
      </body>
    </html>
    """

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), 
                    mimetype='multipart/x-mixed-replace; boundary=frame')

def run_flask():
    app.run(host='127.0.0.1', port=5000, debug=False, use_reloader=False)

# Start Flask in a separate thread
flask_thread = threading.Thread(target=run_flask)
flask_thread.daemon = True
flask_thread.start()

print("Starting camera capture server at http://127.0.0.1:5000")
print("Press SPACE to capture, Q to quit")

old_settings = termios.tcgetattr(sys.stdin)
tty.setraw(sys.stdin.fileno())

try:
    while True:
        key = sys.stdin.read(1)
        if key == ' ':
            frame = picam2.capture_array()
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            filename = f"{PRODUCT_NAME}_{count:03d}.jpg"
            filepath = os.path.join(SAVE_DIR, filename)
            cv2.imwrite(filepath, frame_bgr)
            count += 1
            print(f"Saved: {filename} ({count} total)")
        elif key == 'q':
            break
except KeyboardInterrupt:
    print("Shutting down...")
finally:
    termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_settings)
    picam2.stop()
    print(f"Done! Saved {count} images")