import cv2
import time
import numpy as np
from picamera2 import Picamera2
import paho.mqtt.client as mqtt

# ?? Konfiguracja
BROKER_IP = "XXXXXXXXX"  # IP laptopa (broker)
TOPIC = "stereo/left"        #  Zmien na "stereo/right" na drugiej Pi
FPS = 10                     # np. 10 klatek na sekunde

# ?? Inicjalizacja kamery
picam2 = Picamera2()
picam2.configure(picam2.create_preview_configuration(main={"format": "RGB888", "size": (640, 480)}))
picam2.start()

# ?? MQTT klient
client = mqtt.Client()
client.connect(BROKER_IP, 1883, 60)
client.loop_start()

print(f"? Polaczono z brokerem MQTT ({BROKER_IP}) i publikujedo tematu: {TOPIC}")

# ?? Petla publikowania klatek
while True:
    frame = picam2.capture_array()
    _, jpeg = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    client.publish(TOPIC, jpeg.tobytes())
    time.sleep(1 / FPS)
