import paho.mqtt.client as mqtt
import socket
import struct
import numpy as np
import cv2
from picamera2 import Picamera2
import time

# ?? Konfiguracja MQTT
BROKER_IP = 'XXXXXXXXX'  # IP laptopa (broker MQTT)
TOPIC = 'blocks/left'        # Zmie na 'blocks/right' dla drugiej Pi

# ?? MQTT klient
client = mqtt.Client()
client.connect(BROKER_IP, 1883, 60)
client.loop_start()

# ?? Kamera
picam2 = Picamera2()
config = picam2.create_preview_configuration(main={"format": "RGB888", "size": (640, 480)})
picam2.configure(config)
picam2.start()

# ?? Parametry blo
frame_w, frame_h = 640, 480
block_w, block_h = 80, 80
threshold = 5
refresh_interval = 90

previous_frame = None
frame_id = 0

while True:
    frame = picam2.capture_array()
    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

    if previous_frame is None:
        previous_frame = frame.copy()

    frame_id += 1
    send_all_blocks = (frame_id == 1 or frame_id % refresh_interval == 0)

    for y in range(0, frame_h, block_h):
        for x in range(0, frame_w, block_w):
            block = frame[y:y+block_h, x:x+block_w]
            prev_block = previous_frame[y:y+block_h, x:x+block_w]

            diff = np.mean(np.abs(block.astype(np.int16) - prev_block.astype(np.int16)))
            if not send_all_blocks and diff < threshold:
                continue

            # Kompresuj blok do JPEG
            _, buffer = cv2.imencode('.jpg', block, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            jpeg_bytes = buffer.tobytes()

            # Nagwek: x, y, frame_id, data_len
            header = struct.pack(">HHHI", x, y, frame_id, len(jpeg_bytes))
            payload = header + jpeg_bytes

            # Wylij jako MQTT wiadomo
            client.publish(TOPIC, payload)

    previous_frame = frame.copy()
